#!/usr/bin/env bash
# Print the memory this container can still take, in whole GiB.
# Inside a container `free` can count page cache as used, so read the cgroup limit directly.
c=/sys/fs/cgroup
if [ -r $c/memory.max ] && [ "$(cat $c/memory.max)" != max ]; then
  awk -v max="$(cat $c/memory.max)" '$1=="anon"||$1=="shmem"{u+=$2} END{printf "%d\n", (max-u)/2^30}' $c/memory.stat
else
  awk '/MemAvailable/{printf "%d\n", $2/2^20}' /proc/meminfo
fi
