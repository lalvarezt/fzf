#include <errno.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
  if (argc < 3) return 2;
  pid_t pid = fork();
  if (pid < 0) return 111;
  if (pid == 0) {
    execv(argv[2], argv + 2);
    _exit(127);
  }
  int status;
  struct rusage usage;
  while (wait4(pid, &status, 0, &usage) < 0) {
    if (errno != EINTR) return 111;
  }
  FILE *file = fopen(argv[1], "w");
  if (!file) return 111;
  fprintf(file, "%ld %.6f %.6f\n", usage.ru_maxrss,
          usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1000000.0,
          usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1000000.0);
  if (fclose(file) != 0) return 111;
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
