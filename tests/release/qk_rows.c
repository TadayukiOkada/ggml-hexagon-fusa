// Verify the v73 in-place handoff without a DSP or SDK.
#include <assert.h>
#include "htp-v73-norm-rope.h"

static void check_pair(uint32_t width, uint32_t heads, uint32_t tokens) {
    struct htp_tensor t[6] = {0};
    struct htp_op_desc op[2] = {0};
    struct htp_unary_kernel_params u = { .n_hvx = 4, .flags = HTP_UNARY_FLAG_BCAST_SRC1, .vtcm_size = 4096 };
    struct htp_rope_kernel_params r = { .n_hvx = 4, .vtcm_size = 2048 };
    const uint32_t len = 2 * width * heads * tokens;
    const size_t capacity = len + u.vtcm_size;

    t[0].type = HTP_TYPE_F16;
    t[1].type = HTP_TYPE_F32;
    t[1].ne[1] = 1;
    t[2] = (struct htp_tensor) {
        .data = 4096, .size = len, .type = HTP_TYPE_F16,
        .ne = {width, heads, tokens, 1}, .nb = {2, 2 * width, 2 * width * heads, len},
    };
    t[3] = t[2];
    t[4].size = t[5].size = 1024;
    t[4].data = t[2].data - t[4].size;
    t[5].data = t[2].data + len;
    op[0].opcode = HTP_OP_RMS_NORM_MUL;
    op[0].src[0] = 0;
    op[0].src[1] = 1;
    op[0].dst[0] = 2;
    op[1].opcode = HTP_OP_ROPE;
    op[1].params[1] = width;
    op[1].params[2] = 2;
    op[1].src[0] = 2;
    op[1].src[1] = 4;
    op[1].src[2] = 5;
    op[1].dst[0] = 3;
    memcpy(op[0].kernel_params, &u, sizeof(u));
    memcpy(op[1].kernel_params, &r, sizeof(r));

    if (tokens != HTP_V73_QK_TOKENS) {
        assert(!HTP_V73_QK_MAYBE_PAIR(op, 0, 2, t, 6));
    } else {
        assert(HTP_V73_QK_MAYBE_PAIR(op, 0, 2, t, 6));
    }
    if (width != 128 || tokens != HTP_V73_QK_TOKENS || (heads != 16 && heads != 4)) {
        assert(!htp_v73_qk_bytes(op, t, 6, capacity));
        return;
    }
    assert(HTP_V73_QK_MAYBE_PAIR(op, 0, 2, t, 6));
    assert(!HTP_V73_QK_MAYBE_PAIR(op, 0, 1, t, 6));
    assert(!HTP_V73_QK_MAYBE_PAIR(op, 1, 2, t, 6));
    assert(!HTP_V73_QK_MAYBE_PAIR(op, 0, 2, t, 2));
    {
        struct htp_op_desc batch[3] = {0};
        batch[0].opcode = HTP_OP_ADD;
        batch[1] = op[0];
        batch[2] = op[1];
        assert(!HTP_V73_QK_MAYBE_PAIR(batch, 0, 3, t, 6));
        assert(HTP_V73_QK_MAYBE_PAIR(batch, 1, 3, t, 6));
        assert(!HTP_V73_QK_MAYBE_PAIR(batch, 2, 3, t, 6));
    }
    assert(htp_v73_qk_bytes(op, t, 6, capacity) == len);
    assert(!htp_v73_qk_bytes(op, t, 5, capacity));
    assert(!htp_v73_qk_bytes(op, t, 6, capacity - 1));
    assert(!htp_v73_qk_bytes(op, t, 6, len - 1));
    ++t[4].data;
    assert(!htp_v73_qk_bytes(op, t, 6, capacity));
    --t[4].data;
    --t[5].data;
    assert(!htp_v73_qk_bytes(op, t, 6, capacity));
    op[1].src[2] = 0xffff;
    assert(htp_v73_qk_bytes(op, t, 5, capacity) == len);

#define REJECT_PRE(field, val) do {                       \
        const uint64_t saved = (field);                   \
        (field) = (val);                                  \
        assert(!HTP_V73_QK_MAYBE_PAIR(op, 0, 2, t, 6));   \
        assert(!htp_v73_qk_bytes(op, t, 6, capacity));    \
        (field) = saved;                                  \
    } while (0)
    REJECT_PRE(op[0].opcode, HTP_OP_RMS_NORM);
    REJECT_PRE(op[1].opcode, HTP_OP_RMS_NORM);
    REJECT_PRE(op[0].dst[0], 0xffff);
    REJECT_PRE(t[2].ne[2], tokens - 1);
    REJECT_PRE(t[2].ne[2], tokens + 1);
#undef REJECT_PRE
#define REJECT(field, val) do {                            \
        const uint64_t saved = (field);                   \
        (field) = (val);                                  \
        assert(!htp_v73_qk_bytes(op, t, 6, capacity));     \
        (field) = saved;                                  \
    } while (0)
    REJECT(op[1].src[0], 3);
    REJECT(op[1].params[1], width / 2);
    REJECT(op[1].params[2], 40);
    REJECT(op[1].params[7], 1);
    REJECT(op[1].params[15], 64);
    REJECT(op[0].flags, HTP_OPFLAGS_STUB);
    REJECT(t[3].data, t[2].data + 128);
    REJECT(t[3].nb[2], 0);
    REJECT(t[3].type, HTP_TYPE_F32);
    REJECT(t[2].size, len - 1);
    REJECT(t[1].ne[1], 2);
    REJECT(t[0].type, HTP_TYPE_F32);
#undef REJECT
    r.vtcm_size = u.vtcm_size + 1;
    memcpy(op[1].kernel_params, &r, sizeof(r));
    assert(!htp_v73_qk_bytes(op, t, 6, capacity));
    r.n_hvx = 3;
    memcpy(op[1].kernel_params, &r, sizeof(r));
    assert(!htp_v73_qk_bytes(op, t, 6, capacity + 1));
}

int main(void) {
    assert(HTP_V73_QK_TOKENS == 512u);
    check_pair(128, 16, 512);
    check_pair(128, 4, 512);
    check_pair(128, 8, 512);
    check_pair(128, 16, 1);
    check_pair(128, 16, 256);
    check_pair(128, 16, 511);
    check_pair(128, 16, 513);
    check_pair(256, 4, 512);
    check_pair(256, 8, 256);
    check_pair(256, 1, 256);
    check_pair(512, 8, 256);
    check_pair(512, 1, 256);
    return 0;
}
