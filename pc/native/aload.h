// aload: load NDK-built aarch64 objects into a static bionic process (aload.cpp).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void* al_dlopen(const char* path, int flags);
void* al_dlsym(void* handle, const char* name);
char* al_dlerror(void);
int al_dlclose(void* handle);
// Loads an NDK-built PIE executable and runs it with these arguments; does not return
// (the program's exit status becomes this process's), except 127 when it cannot be loaded.
int al_run(const char* path, int argc, char** argv, char** envp);

#ifdef __cplusplus
}
#endif
