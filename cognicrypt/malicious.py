"""
Malicious Behavior Specification — Definitions 5-6.

Defines Φ_mal: a set of L_CogniCrypt formulas encoding distinct classes
of malicious behavior using first-order linear temporal logic.

Example Specifications from the paper:
  - Data Exfiltration:           φ_exfil
  - Privilege Escalation:        φ_privesc
  - Persistence Installation:    φ_persist
  - Polymorphic Self-Modification: φ_poly
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MaliciousSpecification:
    """
    A single malicious behavior specification.

    Attributes:
        name: Human-readable name.
        formula: LTL formula string (L_CogniCrypt syntax).
        syscalls: System calls that indicate this behavior.
        file_patterns: File paths that indicate this behavior.
        description: Description of the malicious behavior.
    """
    name: str
    formula: str
    syscalls: list[str]
    file_patterns: list[str]
    description: str

    def matches_trace(self, syscalls: list[str], file_accesses: list[str]) -> bool:
        """
        Check if a trace matches this specification.
        Simplified check based on syscall and file access patterns.
        """
        syscall_match = any(sc in syscalls for sc in self.syscalls)
        file_match = any(
            any(pat in fa for pat in self.file_patterns)
            for fa in file_accesses
        )
        return syscall_match or file_match


# ──────── Built-in Specifications (Definition 6, Example Specifications) ────────

BUILTIN_SPECS = [
    MaliciousSpecification(
        name="data_exfiltration",
        formula="F(read(f_sensitive) ∧ F(send(socket, data)))",
        syscalls=["read", "sendto", "sendmsg", "write"],
        file_patterns=["/etc/shadow", "/etc/passwd", ".ssh/", "id_rsa", ".gnupg/"],
        description="Data exfiltration: reads sensitive files then sends data over network.",
    ),
    MaliciousSpecification(
        name="privilege_escalation",
        formula="F(uid(σ) ≠ 0 ∧ X(uid(σ) = 0))",
        syscalls=["setuid", "setgid", "seteuid", "setegid", "setreuid"],
        file_patterns=["/etc/sudoers", "/usr/bin/sudo"],
        description="Privilege escalation: transitions from non-root to root UID.",
    ),
    MaliciousSpecification(
        name="persistence_installation",
        formula="F(writes_to(σ, cron) ∨ writes_to(σ, systemd))",
        syscalls=["write", "open", "creat", "rename"],
        file_patterns=[
            "/etc/cron", "/var/spool/cron", "/etc/systemd/",
            "/etc/init.d/", ".bashrc", ".profile", "/etc/rc.local",
        ],
        description="Persistence: writes to cron, systemd, or startup scripts.",
    ),
    MaliciousSpecification(
        name="polymorphic_self_modification",
        formula="F(mprotect(σ, RWX) ∧ F(write(σ, .text)))",
        syscalls=["mprotect", "mmap", "munmap"],
        file_patterns=[],
        description="Polymorphic self-modification: makes code pages writable then modifies them.",
    ),
    MaliciousSpecification(
        name="reverse_shell",
        formula="F(socket(σ) ∧ F(connect(σ) ∧ F(dup2(σ) ∧ execve(σ))))",
        syscalls=["socket", "connect", "dup2", "execve"],
        file_patterns=["/bin/sh", "/bin/bash"],
        description="Reverse shell: opens socket, connects, redirects I/O, then spawns shell.",
    ),
    MaliciousSpecification(
        name="keylogging",
        formula="F(open(σ, /dev/input) ∧ G(read(σ) ∧ F(write(σ, logfile))))",
        syscalls=["open", "read", "write", "ioctl"],
        file_patterns=["/dev/input/", "/dev/uinput"],
        description="Keylogging: reads from input devices and logs keystrokes.",
    ),
    MaliciousSpecification(
        name="ransomware",
        formula="F(open(σ, user_files) ∧ F(encrypt(σ) ∧ write(σ, ransom_note)))",
        syscalls=["open", "read", "write", "rename", "unlink"],
        file_patterns=[".encrypted", "RANSOM_NOTE", "README_DECRYPT"],
        description="Ransomware: encrypts user files and drops ransom note.",
    ),
    MaliciousSpecification(
        name="rootkit",
        formula="F(writes_to(σ, kernel_module) ∨ ptrace(σ, PTRACE_ATTACH))",
        syscalls=["ptrace", "init_module", "finit_module", "delete_module"],
        file_patterns=["/lib/modules/", "/proc/", "/sys/"],
        description="Rootkit: installs kernel modules or uses ptrace for process injection.",
    ),
    MaliciousSpecification(
        name="cryptominer",
        formula="F(high_cpu(σ) ∧ G(compute(σ) ∧ F(send(σ, pool_addr))))",
        syscalls=["clone", "sched_setaffinity", "sendto"],
        file_patterns=[],
        description="Cryptominer: high CPU usage with network communication to mining pool.",
    ),
    MaliciousSpecification(
        name="anti_debugging",
        formula="F(ptrace(σ, PTRACE_TRACEME) ∨ timing_check(σ))",
        syscalls=["ptrace", "getpid", "gettimeofday", "clock_gettime"],
        file_patterns=["/proc/self/status", "/proc/self/maps"],
        description="Anti-debugging: detects debugger or sandbox environment.",
    ),
]
