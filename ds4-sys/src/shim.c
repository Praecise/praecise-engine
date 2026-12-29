/* Our own glue, compiled together with ds4 so it sees the real struct
 * layouts: ds4_engine_options is large and changes between ds4 releases, so
 * Rust never mirrors it. Rust passes the few values it chooses and this fills
 * in the options the way ds4_cli.c does. */
#include <setjmp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ds4.h"
#include "ds4_gpu_mgpu.h"

#undef exit

/* While `guard` is set on this thread, ds4 calling exit() returns control to
 * the guarded call as an error. The memory ds4 held at that point is leaked:
 * it was about to be released by the process ending. */
static _Thread_local jmp_buf *guard = NULL;
static _Thread_local int guard_code = 0;

void pd4_exit(int code) {
    if (guard) {
        guard_code = code;
        longjmp(*guard, 1);
    }
    exit(code);
}

int pd4_last_exit_code(void) { return guard_code; }

typedef struct {
    int cuda;                   /* 1: CUDA backend, 0: CPU */
    int context_size;
    int n_threads;              /* 0: ds4 default */
    int ssd_streaming;
    uint32_t cache_experts;     /* 0: by bytes or the ds4 default */
    uint64_t cache_bytes;       /* 0: by experts or the ds4 default */
    uint64_t gpu_vram_bytes;    /* CUDA: resident budget (ds4 --gpu-vram); 0: none given */
    int layer_range;            /* 1: open only layers layer_lo..layer_hi (a stage) */
    uint32_t layer_lo;
    uint32_t layer_hi;
} pd4_open_params;

int pd4_abi_version(void) { return 2; }

static int open_backend(const char *model_path, const pd4_open_params *p,
                        ds4_engine **out, ds4_backend backend) {
    ds4_engine_options o;
    memset(&o, 0, sizeof(o));
    o.model_path = model_path;
    o.backend = backend;
    o.mtp_draft_tokens = 1;
    o.mtp_margin = 3.0f;
    o.context_size = p->context_size;
    o.placement_ctx_hint = p->context_size;
    o.n_threads = p->n_threads;
    o.ssd_streaming = p->ssd_streaming != 0;
    o.ssd_streaming_cache_experts = p->cache_experts;
    o.ssd_streaming_cache_bytes = p->cache_bytes;
    o.layer_range = p->layer_range != 0;
    o.layer_lo = p->layer_lo;
    o.layer_hi = p->layer_hi;
    jmp_buf jb;
    if (setjmp(jb)) {
        guard = NULL;
        *out = NULL;
        return -2;
    }
    guard = &jb;
    int rc;
    if (backend == DS4_BACKEND_CUDA && p->gpu_vram_bytes != 0) {
        ds4_gpu_config g;
        memset(&g, 0, sizeof(g));
        g.n_gpus = 1;
        g.device_indices[0] = 0;
        g.vram_bytes[0] = (size_t)p->gpu_vram_bytes;
        rc = ds4_engine_create_with_gpu_config(out, &o, &g);
    } else {
        rc = ds4_engine_open(out, &o);
    }
    guard = NULL;
    return rc;
}

int pd4_open(const char *model_path, const pd4_open_params *p, ds4_engine **out) {
    return open_backend(model_path, p, out, p->cuda ? DS4_BACKEND_CUDA : DS4_BACKEND_CPU);
}

#ifdef PD4_METAL
int pd4_open_metal(const char *model_path, const pd4_open_params *p, ds4_engine **out) {
    return open_backend(model_path, p, out, DS4_BACKEND_METAL);
}
#endif

int pd4_session_create(ds4_session **out, ds4_engine *e, int ctx_size) {
    jmp_buf jb;
    if (setjmp(jb)) {
        guard = NULL;
        *out = NULL;
        return -2;
    }
    guard = &jb;
    int rc = ds4_session_create(out, e, ctx_size);
    guard = NULL;
    return rc;
}

/* ---- Ergo stage API: plain-C views of ds4_stage_*, f32 hidden states only
 * (bf16 transport failed the strict equivalence check). ---- */
typedef struct {
    uint32_t n_layer, lo, hi, hidden, vocab, n_swa;
    int has_embedding, has_head;
} pd4_stage_info;

int pd4_stage_info_get(ds4_engine *e, pd4_stage_info *out) {
    ds4_stage_info i;
    memset(&i, 0, sizeof(i));
    int rc = ds4_stage_get_info(e, &i);
    if (rc) return rc;
    out->n_layer = i.n_layer; out->lo = i.lo; out->hi = i.hi;
    out->hidden = i.hidden; out->vocab = i.vocab; out->n_swa = i.n_swa;
    out->has_embedding = i.has_embedding; out->has_head = i.has_head;
    return 0;
}

int pd4_stage_embed(ds4_session *s, const int *tokens, uint32_t n, float *out, char *err, size_t errlen) {
    return ds4_stage_embed(s, tokens, n, out, DS4_STAGE_F32, err, errlen);
}

int pd4_stage_forward(ds4_session *s, uint32_t pos0, uint32_t n, const float *in, float *out, char *err,
                      size_t errlen) {
    return ds4_stage_forward(s, pos0, n, in, out, DS4_STAGE_F32, err, errlen);
}

int pd4_stage_logits(ds4_session *s, const float *row, float *logits, char *err, size_t errlen) {
    return ds4_stage_logits(s, row, DS4_STAGE_F32, logits, err, errlen);
}

int pd4_stage_rewind(ds4_session *s, uint32_t pos, char *err, size_t errlen) {
    return ds4_stage_rewind(s, pos, err, errlen);
}

uint32_t pd4_stage_max_tokens(ds4_session *s) { return ds4_stage_max_tokens(s); }
uint32_t pd4_stage_pos(ds4_session *s) { return ds4_stage_pos(s); }
void pd4_stage_reset(ds4_session *s) { ds4_stage_reset(s); }
