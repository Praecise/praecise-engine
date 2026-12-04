/* Force-included into every C file ds4-sys compiles. ds4 reports a model it
 * cannot open or accept with exit(1), which would take the whole host process
 * (a node serving other models) down with it. exit is redirected to
 * pd4_exit, which the shim turns into an error return while an open is in
 * progress and into a real exit otherwise. */
#include <stdlib.h>

void pd4_exit(int code) __attribute__((noreturn));
#define exit(code) pd4_exit(code)
