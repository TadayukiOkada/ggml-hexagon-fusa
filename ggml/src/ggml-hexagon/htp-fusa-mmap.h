#pragma once

// Host-side recovery. Included after the private session and batch definitions.
// Adapted in part from GenieX (BSD 3-Clause, see licenses/GenieX-LICENSE).
static void htp_drop_batch(ggml_hexagon_session * sess) {
    // Batches in flight may still signal an older sequence on the same slots.
    // Let them finish first, or the DSP overwrites the values stored below.
    sess->flush_pending(true);
    if (sess->last_error > HTP_STATUS_OK || htp_session_refuses(sess)) {
        htp_session_drop_batch(sess);  // the session stays failed, and so does everybody who waits for it
        sess->phys_peers.clear();
        sess->virt_peers.clear();
        return;
    }
    // A copy wait, collective peer, or recorded event can already be queued in another session.
    // Signal HTP_STATUS_INTERNAL_ERR so no waiting consumer treats uncopied/uncomputed data as valid,
    // while keeping this healthy session recoverable after the caller handles the host exception.
    htp_session_each_signal(sess, [&](const std::shared_ptr<htp_fence_pool_state> &,
                                      volatile uint32_t * slot, uint32_t seq, uint32_t opcode) {
        htp_session_signal_error(slot, seq);
        if (opcode == HTP_OP_FENCE) {
            std::lock_guard<std::mutex> lock(sess->guard.fences_mtx);
            auto & drops = sess->guard.recoverable_drops;
            drops.erase(std::remove_if(drops.begin(), drops.end(),
                                       [slot](const auto & p) { return p.first == slot; }),
                        drops.end());
            drops.push_back({ slot, seq });
        }
    });
    htp_session_release_assembled_fences(sess, /*quarantine=*/false);
    sess->op_batch->reset();
    sess->phys_peers.clear();
    sess->virt_peers.clear();
}

// enqueue_op may flush an earlier batch when the next op does not fit.
// Finish those flushes before adding any rank of the new collective.
static void htp_reserve_collective(const std::vector<ggml_backend_t> & backends,
                                   const std::vector<const ggml_tensor *> & data,
                                   const std::vector<const ggml_tensor *> & sync) {
    htp_opnode op(HTP_OP_ALLREDUCE);
    for (auto * t : data) {
        op.inputs.push_back(t);
        op.outputs.push_back(t);
    }
    for (auto * t : sync) {
        op.inputs.push_back(t);
    }
    for (auto * backend : backends) {
        auto * sess = static_cast<ggml_hexagon_session *>(backend->context);
        if (sess->op_batch->full() || !sess->op_batch->fit_tensors(op)) {
            sess->flush_async();
        }
    }
}

// flush_peers consumes the dependency sets and can submit a peer before this
// rank. Resolve every mapping first, while the entire group is still on the
// host. This covers both ALLREDUCE and its fused ADD without fabricating an
// entry or exit signal for data that was never reduced.
static void htp_prepare_collective(ggml_hexagon_session * root) {
    std::vector<ggml_hexagon_session *> group { root };
    bool bad_group = false;
    uint32_t bad_err = HTP_STATUS_INTERNAL_ERR;
    auto visit = [&](ggml_hexagon_session * peer) {
        if (!peer) {
            return;
        }
        if (peer->guard.ended || !peer->op_batch) {
            // Do not traverse or drop an ended peer whose op_batch was freed, but propagate any error.
            if (peer->guard.lost || peer->last_error > HTP_STATUS_OK) {
                bad_group = true;
                if (peer->last_error > HTP_STATUS_OK) {
                    bad_err = peer->last_error.load();
                }
            }
            return;
        }
        if (std::find(group.begin(), group.end(), peer) == group.end()) {
            group.push_back(peer);
        }
    };
    for (size_t i = 0; i < group.size(); ++i) {
        auto * sess = group[i];
        for (auto * peer : sess->phys_peers) visit(peer);
        for (auto * peer : sess->virt_peers) visit(peer);
    }
    for (auto * sess : group) {
        const bool unsafe_data = htp_session_batch_has_unsafe_data(sess);
        if (unsafe_data) {
            htp_session_note_failure(sess, "prepare_collective", (uint32_t) AEE_EBADSTATE,
                                     "collective references a quarantined buffer");
        }
        if (htp_session_refuses(sess) || sess->last_error > HTP_STATUS_OK || unsafe_data) {
            bad_group = true;
            if (sess->last_error > HTP_STATUS_OK) {
                bad_err = sess->last_error.load();
            }
        }
    }
    if (bad_group) {
        for (auto * sess : group) {
            htp_session_set_error(sess, bad_err);
            htp_session_drop_batch(sess);
            sess->phys_peers.clear();
            sess->virt_peers.clear();
        }
        return;
    }
    try {
        for (auto * sess : group) {
            if (!sess->op_batch->empty()) sess->mmap_buffers();
            sess->op_batch->has_allreduce = false;
        }
    } catch (...) {
        for (auto * sess : group) htp_drop_batch(sess);
        throw;
    }
}

static void htp_map_largest_first(ggml_hexagon_session * sess,
                                  std::vector<ggml_hexagon_shared_buffer *> & buffers) {
    auto larger = [](const auto * a, const auto * b) {
        if (a->size() != b->size()) return a->size() > b->size();
        if (a->fd() != b->fd()) return a->fd() < b->fd();
        return a->sess->domain_id < b->sess->domain_id;
    };
    std::sort(buffers.begin(), buffers.end(), larger);
    try {
        for (auto * b : buffers) b->mmap();
        return;
    } catch (const std::runtime_error &) {
        // A large late allocation can fail in a fragmented IOVA space.
        // Drain in-flight batches before releasing their mappings.
        sess->flush_pending(true);
        if (htp_session_refuses(sess)) {
            throw;  // not drained: the DSP may still use every one of them
        }
    }

    buffers.clear();
    auto collect = [&](ggml_hexagon_session * s) {
        for (auto * b : s->buffers) {
            if (!b->pinned) buffers.push_back(b);
        }
        for (auto & item : s->cloned_buffers) {
            if (!item.second->pinned) buffers.push_back(item.second.get());
        }
    };
    collect(sess);
    for (auto & sub : sess->mdev.sessions) collect(sub.get());

    for (auto * b : buffers) b->unmap(true);
    std::sort(buffers.begin(), buffers.end(), larger);
    GGML_LOG_INFO("ggml-hex: %s remapping %zu buffers largest first\n", sess->c_name(), buffers.size());
    for (auto * b : buffers) b->mmap();
}

// fork: on 32-bit IOVA (!opt_dma64), every shared buffer appends a 4 KiB guard page.
// A power-of-two default cap (512 MiB / 1 GiB) therefore maps as 2^n + 4 KiB and
// forces the Linux IOMMU allocator to reserve a 2^(n+1)-aligned slot (1 GiB / 2 GiB).
// Subtracting the guard page keeps the mapped size an exact power of two and 4 KiB aligned.
static inline size_t htp_fusa_iova32_mbuf_cap(size_t cap, bool dma64) {
    constexpr size_t guard = 4096;
    if (!dma64 && cap > guard && (cap & (cap - 1)) == 0) {
        return cap - guard;
    }
    return cap;
}
