/* SPDX-License-Identifier: Apache-2.0 */
#include "redimnet2_sv.h"

#include <stdio.h>

int main(int argc, char **argv) {
    const char *model_dir = (argc > 1) ? argv[1] : "models";
    const char *audio_a = (argc > 2) ? argv[2] : "examples/audio/speaker_a_1.wav";
    const char *audio_b = (argc > 3) ? argv[3] : "examples/audio/speaker_a_2.wav";

    redimnet2_sv_config_t cfg = REDIMNET2_SV_CONFIG_INIT;
    cfg.model_dir = model_dir;

    redimnet2_sv_model_t *model = NULL;
    int rc = redimnet2_sv_create(&cfg, &model);
    if (rc != REDIMNET2_SV_OK) {
        fprintf(stderr, "redimnet2_sv_create failed (%d): %s\n", rc, redimnet2_sv_last_error());
        return 1;
    }

    redimnet2_sv_verify_result_t res;
    rc = redimnet2_sv_verify_file(model, audio_a, audio_b, 0.0f, &res);
    if (rc != REDIMNET2_SV_OK) {
        fprintf(stderr, "redimnet2_sv_verify_file failed (%d): %s\n", rc, redimnet2_sv_last_error());
        redimnet2_sv_destroy(&model);
        return 1;
    }

    printf("score=%.4f threshold=%.2f is_same=%s\n",
           res.score, res.threshold, res.is_same ? "true" : "false");

    redimnet2_sv_destroy(&model);
    return 0;
}
