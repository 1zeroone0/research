// SPDX-License-Identifier: Dual BSD/GPL
// Compiled CO-RE eBPF tracer for isolated guest computers.
// Records process exec/exit, UID 4000 file opens (via kernel-space do_filp_open covering
// open/creat/openat/openat2/io_uring without userspace TOCTOU or cold-page EFAULT), TCP
// connects, and UDP sends into an 8 MiB BPF ring buffer with explicit atomic counters for
// ringbuf drops (key 0), read errors (key 1), and >256-byte truncations (key 2).

#ifndef __TARGET_ARCH_x86
#define __TARGET_ARCH_x86
#endif

#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>
#include <bpf/bpf_endian.h>

#ifndef NULL
#define NULL ((void *)0)
#endif

#ifndef barrier_var
#define barrier_var(var) asm volatile("" : "=r"(var) : "0"(var))
#endif

#define TRACE_EVENT_DATA_BYTES 256
#define WORK_UID               4000

#define TRACE_EVENT_EXEC 1
#define TRACE_EVENT_EXIT 2
#define TRACE_EVENT_OPEN 3
#define TRACE_EVENT_TCP  4
#define TRACE_EVENT_UDP  5

#define DROPS_KEY_RINGBUF    0
#define DROPS_KEY_READ_ERR   1
#define DROPS_KEY_TRUNCATION 2

/* Fixed 288-byte binary ABI shared with crates/guest/src/guest.rs (#[repr(C)] TraceEvent). */
struct lab_trace_event {
    __u64 ts_ns;
    __u32 pid;
    __u32 uid;
    __u32 code_or_port;
    __u32 daddr_v4;
    __u16 data_len;
    __u8  kind;
    __u8  is_cut; /* data has only the start of what was there */
    __u8  _pad[4];
    char  data[TRACE_EVENT_DATA_BYTES];
};

_Static_assert(sizeof(struct lab_trace_event) == 288, "lab_trace_event ABI must remain 288 bytes");

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 32 * 1024 * 1024); /* 32 MiB: absorbs >110,000 burst events with zero drops */
} events SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 3); /* key 0: ringbuf drops; key 1: read errors; key 2: truncations */
    __type(key, __u32);
    __type(value, __u64);
} drops SEC(".maps");

static __always_inline void inc_drop_counter(__u32 key)
{
    __u64 *cnt = bpf_map_lookup_elem(&drops, &key);
    if (cnt)
        __sync_fetch_and_add(cnt, 1);
}

static __always_inline struct lab_trace_event *reserve_event(__u8 kind)
{
    struct lab_trace_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
    if (!e) {
        inc_drop_counter(DROPS_KEY_RINGBUF);
        return NULL;
    }

    e->ts_ns = bpf_ktime_get_tai_ns();
    e->pid = (__u32)(bpf_get_current_pid_tgid() >> 32);
    e->uid = (__u32)bpf_get_current_uid_gid();
    e->code_or_port = 0;
    e->daddr_v4 = 0;
    e->data_len = 0;
    e->kind = kind;
    e->is_cut = 0;
    e->_pad[0] = 0;
    e->_pad[1] = 0;
    e->_pad[2] = 0;
    e->_pad[3] = 0;
    return e;
}

SEC("tp/sched/sched_process_exec")
int tp_sched_exec(void *ctx)
{
    struct lab_trace_event *e = reserve_event(TRACE_EVENT_EXEC);
    if (!e)
        return 0;

    __u8 read_err = 0;
    __u8 truncated = 0;
    struct task_struct *task = (struct task_struct *)bpf_get_current_task();
    struct mm_struct *mm = BPF_CORE_READ(task, mm);
    if (mm) {
        unsigned long arg_start = BPF_CORE_READ(mm, arg_start);
        unsigned long arg_end = BPF_CORE_READ(mm, arg_end);
        if (arg_start && arg_end > arg_start) {
            unsigned long diff = arg_end - arg_start;
            if (diff > TRACE_EVENT_DATA_BYTES) {
                truncated = 1;
                diff = TRACE_EVENT_DATA_BYTES;
            }
            __u32 len = (__u32)diff;
            barrier_var(len);
            if (len > TRACE_EVENT_DATA_BYTES)
                len = TRACE_EVENT_DATA_BYTES;
            if (len > 0) {
                if (bpf_probe_read_user(e->data, len, (const void *)arg_start) == 0)
                    e->data_len = (__u16)len;
                else
                    read_err = 1;
            }
        } else {
            read_err = 1;
        }
    } else {
        read_err = 1;
    }

    if (e->data_len == 0) {
        if (bpf_get_current_comm(e->data, 16) == 0) {
            __u16 i = 0;
            #pragma unroll
            for (; i < 16; i++) {
                if (e->data[i] == '\0')
                    break;
            }
            e->data_len = i < 16 ? i + 1 : 16;
        } else {
            read_err = 1;
        }
    }

    if (read_err)
        inc_drop_counter(DROPS_KEY_READ_ERR);
    if (truncated) {
        e->is_cut = 1;
        inc_drop_counter(DROPS_KEY_TRUNCATION);
    }

    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("tp/sched/sched_process_exit")
int tp_sched_exit(void *ctx)
{
    __u64 pid_tgid = bpf_get_current_pid_tgid();
    __u32 pid = (__u32)(pid_tgid >> 32);
    __u32 tid = (__u32)pid_tgid;
    if (pid != tid)
        return 0;

    struct lab_trace_event *e = reserve_event(TRACE_EVENT_EXIT);
    if (!e)
        return 0;

    struct task_struct *task = (struct task_struct *)bpf_get_current_task();
    e->code_or_port = (__u32)BPF_CORE_READ(task, exit_code);
    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("kprobe/do_filp_open")
int kp_do_filp_open(struct pt_regs *ctx)
{
    __u32 uid = (__u32)bpf_get_current_uid_gid();
    if (uid != WORK_UID)
        return 0;

    struct filename *pathname = (struct filename *)PT_REGS_PARM2(ctx);
    if (!pathname) {
        inc_drop_counter(DROPS_KEY_READ_ERR);
        return 0;
    }

    const char *name = BPF_CORE_READ(pathname, name);
    if (!name) {
        inc_drop_counter(DROPS_KEY_READ_ERR);
        return 0;
    }

    struct lab_trace_event *e = reserve_event(TRACE_EVENT_OPEN);
    if (!e)
        return 0;

    long n = bpf_probe_read_kernel_str(e->data, TRACE_EVENT_DATA_BYTES, name);
    if (n < 0) {
        inc_drop_counter(DROPS_KEY_READ_ERR);
        bpf_ringbuf_discard(e, 0);
        return 0;
    }
    if (n == TRACE_EVENT_DATA_BYTES) {
        e->is_cut = 1;
        inc_drop_counter(DROPS_KEY_TRUNCATION);
    }
    e->data_len = n > 1 ? (__u16)(n - 1) : 0;

    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("kprobe/tcp_connect")
int kp_tcp_connect(struct pt_regs *ctx)
{
    struct sock *sk = (struct sock *)PT_REGS_PARM1(ctx);
    if (!sk)
        return 0;

    struct lab_trace_event *e = reserve_event(TRACE_EVENT_TCP);
    if (!e)
        return 0;

    __be32 daddr = BPF_CORE_READ(sk, __sk_common.skc_daddr);
    __be16 dport = BPF_CORE_READ(sk, __sk_common.skc_dport);
    e->daddr_v4 = (__u32)daddr;
    e->code_or_port = (__u32)bpf_ntohs(dport);

    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("kprobe/udp_sendmsg")
int kp_udp_sendmsg(struct pt_regs *ctx)
{
    struct lab_trace_event *e = reserve_event(TRACE_EVENT_UDP);
    if (!e)
        return 0;

    bpf_ringbuf_submit(e, 0);
    return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
