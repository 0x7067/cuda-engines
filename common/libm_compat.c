// The static CUDA archives also call libm. Keep their references compatible
// with the Ubuntu 24.04 serving image when linking on newer x86-64 glibc.
extern float old_atan2f(float, float);
extern float old_sqrtf(float);
__asm__(".symver old_atan2f,atan2f@GLIBC_2.2.5");
__asm__(".symver old_sqrtf,sqrtf@GLIBC_2.2.5");
float __wrap_atan2f(float y, float x) { return old_atan2f(y, x); }
float __wrap_sqrtf(float x) { return old_sqrtf(x); }
