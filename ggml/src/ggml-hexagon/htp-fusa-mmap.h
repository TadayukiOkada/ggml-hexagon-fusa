#pragma once

// Host-side recovery. Included after the private session and batch definitions.
// Adapted in part from GenieX (BSD 3-Clause, see licenses/GenieX-LICENSE).
static void htp_drop_batch(ggml_hexagon_session * sess) {
    // Batches in flight may still signal an older sequence on the same slots.
    // Let them finish first, or the DSP overwrites the values stored below.
    sess->flush_pending(true);
    auto & batch = *sess->op_batch;
    // A copy wait can already be queued in another session. Complete its
    // notification and any recorded events so unwinding can synchronize.
    // The host exception reports the error. A DSP error would abort cleanup.
    for (unsigned i = 0; i < batch.n_ops; ++i) {
        const auto & op = batch.h_ops[i];
        uint16_t ti;
        if (op.opcode == HTP_OP_CPY_FENCE) {
            ti = op.src[1];
        } else if (op.opcode == HTP_OP_FENCE && op.params[1] == 1) {
            ti = op.src[0];
        } else {
            continue;
        }
        const auto & t = batch.h_tens[ti];
        auto * fence = reinterpret_cast<volatile std::atomic<uint32_t> *>(
            static_cast<uintptr_t>(batch.h_bufs[t.bi].base + t.data));
        fence[1].store(HTP_STATUS_OK, std::memory_order_relaxed);
        fence[0].store((uint32_t) op.params[0], std::memory_order_release);
    }
    batch.reset();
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
    auto visit = [&](ggml_hexagon_session * peer) {
        if (std::find(group.begin(), group.end(), peer) == group.end()) {
            group.push_back(peer);
        }
    };
    for (size_t i = 0; i < group.size(); ++i) {
        auto * sess = group[i];
        for (auto * peer : sess->phys_peers) visit(peer);
        for (auto * peer : sess->virt_peers) visit(peer);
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
