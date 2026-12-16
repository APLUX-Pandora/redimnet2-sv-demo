/* SPDX-License-Identifier: Apache-2.0 */
#ifndef REDIMNET2_SV_H
#define REDIMNET2_SV_H

#include <stddef.h>
#include <stdint.h>

#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  ifdef REDIMNET2_SV_EXPORTS
#    define REDIMNET2_SV_API __declspec(dllexport)
#  else
#    define REDIMNET2_SV_API __declspec(dllimport)
#  endif
#else
#  define REDIMNET2_SV_API __attribute__((visibility("default")))
#endif

#define REDIMNET2_SV_ABI_VERSION    1u
#define REDIMNET2_SV_VERSION_MAJOR  1u
#define REDIMNET2_SV_VERSION_MINOR  0u
#define REDIMNET2_SV_VERSION_PATCH  0u
#define REDIMNET2_SV_VERSION_STRING "1.0.0"

typedef struct redimnet2_sv_model redimnet2_sv_model_t;

enum {
    REDIMNET2_SV_OK             =  0,
    REDIMNET2_SV_ERROR_ARGUMENT = -1,  /* null ptr, duration < min, invalid sr, small buffer */
    REDIMNET2_SV_ERROR_IO       = -2,  /* missing file, decode failure, unsupported format */
    REDIMNET2_SV_ERROR_BACKEND  = -3,  /* aidem decrypt failure or QNN HTP failure */
    REDIMNET2_SV_ERROR_STATE    = -4,  /* invalid handle state */
    REDIMNET2_SV_ERROR_INTERNAL = -5,  /* other internal failure */
};

typedef struct {
    uint32_t                 struct_size;        /* sizeof(redimnet2_sv_config_t) */
    uint32_t                 abi_version;        /* REDIMNET2_SV_ABI_VERSION */
    const char              *model_dir;          /* model directory containing models.json + targets/ */
    const pandora_runtime_t *runtime;            /* optional shared Pandora Runtime; NULL = default HTP burst */
    float                    default_threshold;  /* <=0 -> models.json default (0.45) */
    float                    min_duration_sec;   /* <=0 -> models.json default (0.3s) */
    uint32_t                 reserved[4];
} redimnet2_sv_config_t;

#define REDIMNET2_SV_CONFIG_INIT \
    { sizeof(redimnet2_sv_config_t), REDIMNET2_SV_ABI_VERSION, NULL, NULL, 0.0f, 0.0f, {0, 0, 0, 0} }

typedef struct {
    uint32_t struct_size;
    uint32_t embedding_dim;         /* 192 */
    uint32_t sample_rate;           /* 16000 */
    uint32_t window_frames;         /* 496 (~5s) */
    float    default_threshold;     /* 0.45 */
    float    min_duration_sec;      /* 0.3 */
    char     model_name[64];
} redimnet2_sv_info_t;

typedef struct {
    float   score;                  /* cosine similarity [-1.0, 1.0] */
    float   threshold;              /* threshold used for decision */
    int32_t is_same;                /* 1 = same speaker, 0 = different speaker */
} redimnet2_sv_verify_result_t;

/* Version & error reporting */
REDIMNET2_SV_API const char *redimnet2_sv_version(void);
REDIMNET2_SV_API const char *redimnet2_sv_last_error(void);

/* Lifecycle */
REDIMNET2_SV_API int redimnet2_sv_create(const redimnet2_sv_config_t *cfg, redimnet2_sv_model_t **out_model);
REDIMNET2_SV_API int redimnet2_sv_destroy(redimnet2_sv_model_t **model);
REDIMNET2_SV_API int redimnet2_sv_get_info(const redimnet2_sv_model_t *model, redimnet2_sv_info_t *out_info);

/* Embedding extraction: normalize != 0 outputs L2 unit vector; emb_capacity >= embedding_dim(192) */
REDIMNET2_SV_API int redimnet2_sv_embed_file(
    redimnet2_sv_model_t *model,
    const char *audio_path,
    int32_t normalize,
    float *out_emb,
    uint32_t emb_capacity);

REDIMNET2_SV_API int redimnet2_sv_embed_bytes(
    redimnet2_sv_model_t *model,
    const void *data,
    size_t size,
    int32_t normalize,
    float *out_emb,
    uint32_t emb_capacity);

REDIMNET2_SV_API int redimnet2_sv_embed_pcm(
    redimnet2_sv_model_t *model,
    const float *pcm,
    size_t num_samples,
    int32_t sample_rate,
    int32_t normalize,
    float *out_emb,
    uint32_t emb_capacity);

/* 1:1 verification: threshold <= 0.0f uses model default_threshold */
REDIMNET2_SV_API int redimnet2_sv_verify_file(
    redimnet2_sv_model_t *model,
    const char *path_a,
    const char *path_b,
    float threshold,
    redimnet2_sv_verify_result_t *out_result);

REDIMNET2_SV_API int redimnet2_sv_verify_pcm(
    redimnet2_sv_model_t *model,
    const float *pcm_a, size_t len_a, int32_t sr_a,
    const float *pcm_b, size_t len_b, int32_t sr_b,
    float threshold,
    redimnet2_sv_verify_result_t *out_result);

/* Pure cosine similarity */
REDIMNET2_SV_API int redimnet2_sv_cosine_similarity(
    const float *emb_a,
    const float *emb_b,
    uint32_t dim,
    float *out_score);

#ifdef __cplusplus
}
#endif

#endif /* REDIMNET2_SV_H */
