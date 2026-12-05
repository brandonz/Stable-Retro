// stable-retro: keep melonDS's debug output off the host program's stdout.
//
// melonDS prints with bare printf() all over the emulator (every savestate load prints
// the MPU regions, SRAM flushes print once per frame while a game saves, ...), which
// floods the output of training scripts. These definitions take the place of the C
// library's printf/puts/putchar for calls made inside this core only (the static linker
// binds the core's own references to them; other libraries keep the real ones). Compilers
// turn some printf() calls into puts()/putchar(), hence all three.
//
// Set MELONDS_LOG=1 in the environment to get the messages back, on stderr.

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

static bool log_enabled()
{
    static const bool enabled = std::getenv("MELONDS_LOG") != nullptr;
    return enabled;
}

extern "C" int printf(const char* __restrict format, ...)
{
    if (!log_enabled())
        return 0;
    va_list args;
    va_start(args, format);
    int n = vfprintf(stderr, format, args);
    va_end(args);
    return n;
}

extern "C" int puts(const char* s)
{
    if (!log_enabled())
        return 0;
    return fputs(s, stderr) < 0 ? EOF : fputc('\n', stderr);
}

extern "C" int putchar(int c)
{
    if (!log_enabled())
        return c;
    return fputc(c, stderr);
}
