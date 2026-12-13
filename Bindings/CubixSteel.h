// Cubix Steel ABI v1. One serial caller per handle. All pointers are borrowed
// during the call. Pass UTF-8 NUL-terminated strings and aligned float buffers.
#ifndef CUBIX_STEEL_H
#define CUBIX_STEEL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Ordered scalar actuator names separated by LF, without a trailing LF.
// Returns NULL on invalid input or initialization failure.
void *cubix_create(const char *scene_folder, const char *joint_names, int32_t worlds);
// World-major [worlds, joints], absolute radians. NULL actions reset all worlds.
// 'count' is the number of floats in each buffer. Output is post-step position.
// 0 = success, 1 = wrong count, 2 = invalid action or simulation failure.
int32_t cubix_step(void *handle, const float *actions, float *positions, int32_t count);
// Release a non-NULL handle exactly once, after the last step has returned.
void cubix_close(void *handle);
#ifdef __cplusplus
}
#endif
#endif
