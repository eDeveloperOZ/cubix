// Cubix Steel ABI v1 + additive v2 extensions. One serial caller per handle.
// All pointers are borrowed during the call. Pass UTF-8 NUL-terminated strings
// and naturally aligned float buffers.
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

// --- ABI v2 additive extensions ---
// Returns the supported ABI version (2).
int32_t cubix_abi_version(void);
// Write active world and joint counts. Returns 0 on success.
int32_t cubix_info(void *handle, int32_t *out_worlds, int32_t *out_joints);
// Write joint lower and upper bounds in radians (`count == joints`).
// 0 = success, 1 = wrong count.
int32_t cubix_joint_limits(void *handle, float *out_low, float *out_high, int32_t count);
// Read description-frame poses for LF-separated body names.
// Output layout: world-major [worlds, bodies, 7] as (x, y, z, qw, qx, qy, qz).
// 'count' is total floats (`worlds * bodies * 7`).
// 0 = success, 1 = wrong count, 2 = unknown body or read failure.
int32_t cubix_body_poses(void *handle, const char *body_names, float *out_poses, int32_t count);
#ifdef __cplusplus
}
#endif
#endif
