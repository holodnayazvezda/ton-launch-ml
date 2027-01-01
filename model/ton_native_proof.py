"""Verify fresh TON account heads using a hash-pinned native lite-client."""

import argparse
import base64
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import time


MAINNET_ZERO_ROOT = "F6OpKZKqvqeFp6CQmFomXNMfMj2EnaUSOXN+Mh+wVWk="
HEX_DIGEST = r"[0-9A-Fa-f]{64}"
REFERENCE = rf"\(-?\d+,[0-9A-Fa-f]{{16}},\d+\):{HEX_DIGEST}:{HEX_DIGEST}"
BLOCK = re.compile(rf"\((-?\d+),([0-9A-Fa-f]{{16}}),(\d+)\):({HEX_DIGEST}):({HEX_DIGEST})", re.ASCII)
ACCOUNT = re.compile(rf"0:{HEX_DIGEST}", re.ASCII)
ANSI_COLOR = re.compile(r"\x1b\[[\d;]*m")
MAX_TRANSCRIPT_BYTES = 2_000_000
MAX_ACCOUNTS = 32
# lite-client v2026.11 set_fail_timeout uses this process status for its own alarm.
NATIVE_TIMEOUT_EXIT = 7
NATIVE_PROOF_REJECTIONS = ("cannot deserialize liteServer.partialBlockProof", "block proof chain starts from block",
                           "block proof chain is invalid:", "fatal: masterchain zero state id suddenly changed")


class ProofError(ValueError):
    def __init__(self, message, commands=()):
        super().__init__(message)
        self.commands = tuple(commands)


class ProofUnavailable(ProofError):
    """The peer did not provide a usable fresh result within the allowed time."""


class NativeCommandExit(ProofError):
    """The native process returned a nonzero status without a proof rejection."""


def require(condition, message):
    if not condition:
        raise ProofError(message)


def parse_block(value, workchain):
    match = BLOCK.fullmatch(value) if isinstance(value, str) else None
    require(match is not None, "expected a complete TON block ID")
    chain, shard, sequence, root, file_hash = match.groups()
    shard, sequence = int(shard, 16), int(sequence)
    require(chain == str(workchain) and 0 < sequence < 2**32 and int(root, 16) and int(file_hash, 16),
            "block ID has an invalid workchain, sequence or hash")
    if workchain == -1:
        require(shard == 2**63, "invalid masterchain shard")
    else:
        require((shard & -shard) >= 8, "invalid workchain shard prefix")
    return f"({workchain},{shard:016x},{sequence}):{root.upper()}:{file_hash.upper()}", sequence, shard


def native_lines(record):
    return ANSI_COLOR.sub("", record["transcript"])


def one_match(pattern, contents, label):
    matches = list(re.finditer(pattern, contents, re.MULTILINE | re.ASCII))
    require(len(matches) == 1, f"expected one {label} in native output")
    return matches[0]


class NativeProofClient:
    """Use an explicitly adopted mainnet checkpoint and fixed public peer."""

    def __init__(self, *, executable, config, executable_sha256, config_sha256, checkpoint, checkpoint_source,
                 peer_index=0, timeout_seconds=20, max_block_age_seconds=30):
        self.executable = Path(executable).resolve(strict=True)
        self.config = Path(config).resolve(strict=True)
        self.executable_sha256 = self._fixed_digest(executable_sha256)
        self.config_sha256 = self._fixed_digest(config_sha256)
        self.checkpoint, self.checkpoint_seqno, _ = parse_block(checkpoint, -1)
        require(isinstance(checkpoint_source, str) and 1 <= len(checkpoint_source) <= 256
                and checkpoint_source.isprintable(), "checkpoint source must be a short printable provenance label")
        require(type(timeout_seconds) is int and 1 <= timeout_seconds <= 120
                and type(max_block_age_seconds) is int and 1 <= max_block_age_seconds <= 3600,
                "timeout or maximum block age is out of range")
        self.timeout_seconds = timeout_seconds
        self.max_block_age_seconds = max_block_age_seconds
        self._check_files()
        network = json.loads(self.config.read_text())
        require(network["validator"]["zero_state"]["root_hash"] == MAINNET_ZERO_ROOT,
                "configuration does not specify the TON mainnet zero state")
        require(type(peer_index) is int and 0 <= peer_index < len(network["liteservers"]), "invalid liteserver index")
        self.peer_index = peer_index
        peer = network["liteservers"][peer_index]
        public_key = base64.b64decode(peer["id"]["key"], validate=True)
        require(peer["id"]["@type"] == "pub.ed25519" and len(public_key) == 32
                and type(peer["ip"]) is int and type(peer["port"]) is int and 0 < peer["port"] < 65536,
                "invalid liteserver identity in pinned configuration")
        self.source = {
            "kind": "native_lite_client", "network": "ton-mainnet", "checkpoint_source": checkpoint_source,
            "executable_sha256": self.executable_sha256, "config_sha256": self.config_sha256,
            "peer_index": peer_index, "peer_ip": socket.inet_ntoa((peer["ip"] & 0xFFFFFFFF).to_bytes(4, "big")),
            "peer_port": peer["port"], "peer_key_sha256": hashlib.sha256(public_key).hexdigest(),
            "timeout_seconds": timeout_seconds, "max_block_age_seconds": max_block_age_seconds,
        }

    @staticmethod
    def _fixed_digest(value):
        require(isinstance(value, str) and bool(re.fullmatch(HEX_DIGEST, value)), "expected a SHA-256 checksum")
        return value.lower()

    def _check_files(self):
        for path, expected in ((self.executable, self.executable_sha256), (self.config, self.config_sha256)):
            with path.open("rb") as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                        f"pinned file checksum differs: {path.name}")

    def _run(self, action, command, deadline):
        began_at = time.time_ns() // 1_000_000
        began_monotonic = time.monotonic()
        remaining = deadline - began_monotonic
        if remaining <= 0:
            raise ProofUnavailable("native proof deadline reached before next command")
        arguments = [str(self.executable), "-C", str(self.config), "-i", str(self.peer_index),
                     "-L", "30", "-t", str(math.ceil(remaining)), "-c", command]
        output = bytearray()
        failure = None
        timed_out = False
        code = None
        with subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              cwd=self.config.parent) as process:
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([process.stdout], [], [], max(0, remaining))[0]:
                        failure = f"native command timed out: {action}"
                        timed_out = True
                        break
                    chunk = os.read(process.stdout.fileno(), min(65_536, MAX_TRANSCRIPT_BYTES + 1 - len(output)))
                    if not chunk:
                        code = process.wait(timeout=max(0, deadline - time.monotonic()))
                        break
                    output.extend(chunk)
                    if len(output) > MAX_TRANSCRIPT_BYTES:
                        failure = f"native transcript exceeded byte limit: {action}"
                        break
            except subprocess.TimeoutExpired:
                failure = f"native command timed out: {action}"
                timed_out = True
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        returned_at = time.time_ns() // 1_000_000
        elapsed_ms = round((time.monotonic() - began_monotonic) * 1000)
        try:
            transcript = output.decode("utf-8")
        except UnicodeDecodeError:
            transcript = None
            failure = "native output is not valid UTF-8"
            timed_out = False
        record = {
            "action": action, "command": command, "started_utc_ms": began_at, "received_utc_ms": returned_at,
            "elapsed_ms": elapsed_ms, "exit_code": process.returncode if code is None else code,
            "transcript": transcript, "transcript_bytes": len(output), "transcript_sha256": hashlib.sha256(output).hexdigest(),
        }
        normalized = native_lines(record) if transcript is not None else ""
        if any(marker in normalized for marker in NATIVE_PROOF_REJECTIONS):
            raise ProofError(f"native command rejected proof evidence: {action}", [record])
        if timed_out or (failure is None and code == NATIVE_TIMEOUT_EXIT):
            raise ProofUnavailable(f"native command timed out: {action}", [record])
        if failure is None and code is not None and code > 0:
            raise NativeCommandExit(f"native command failed ({code}): {action}", [record])
        if failure or code != 0:
            raise ProofError(failure or f"native command failed ({code}): {action}", [record])
        endpoint = f"{self.source['peer_ip']}:{self.source['peer_port']}"
        marker = f"using liteserver #{self.peer_index} with addr {endpoint}"
        if normalized.splitlines().count(marker) != 1:
            raise ProofError("native output does not identify the pinned liteserver", [record])
        return record

    def _command_deadline(self, deadline_monotonic):
        default = time.monotonic() + self.timeout_seconds
        return default if deadline_monotonic is None else min(default, deadline_monotonic)

    def discover_candidate(self, *, deadline_monotonic=None):
        """Read a server tip hint. Call certify before consuming its contents."""
        self._check_files()
        record = self._run("unverified_tip", "last", self._command_deadline(deadline_monotonic))
        try:
            # Native startup can emit its initial hint before the explicit last command replies.
            hints = re.findall(rf"^latest masterchain block known to server is ({REFERENCE}) created at (\d+) ",
                               native_lines(record), re.MULTILINE | re.ASCII)
            require(1 <= len(hints) <= 2, "missing or ambiguous server tip hint")
            target, sequence, _ = parse_block(hints[-1][0], -1)
            earlier, earlier_sequence, _ = parse_block(hints[0][0], -1)
            require(earlier_sequence < sequence or earlier == target, "server tip hints conflict")
            require(sequence > self.checkpoint_seqno, "server hint is not beyond the adopted checkpoint")
        except ProofError as error:
            raise ProofError(str(error), [record]) from error
        return {"status": "unverified_candidate", "masterchain_block": target, "masterchain_seqno": sequence,
                "claimed_gen_utc": int(hints[-1][1]), "source": self.source.copy(), "commands": [record]}

    @staticmethod
    def _exact_proof(run, action, source, target):
        response = run(action, f"blkproofchain {source} {target}")
        output = native_lines(response)
        request = one_match(rf"\tgot block proof request from ({REFERENCE}) to ({REFERENCE}) with mode=4097$",
                            output, "explicit source-to-target proof request")
        confirmed = one_match(rf"^valid complete proof chain: last block is ({REFERENCE}), last key block is ",
                              output, "complete target proof")
        require(parse_block(request[1], -1)[0] == source
                and parse_block(request[2], -1)[0] == parse_block(confirmed[1], -1)[0] == target,
                "proof request or result named a different checkpoint or target")
        require(request.start() < confirmed.start(), "native proof markers are out of order")
        return output, confirmed.end()

    def _proof_time(self, run, target):
        output, proved_at = self._exact_proof(run, "masterchain_proof", self.checkpoint, target)
        stamp = one_match(r"^last block in chain was generated at (\d+) \(", output, "proved masterchain time")
        require(proved_at < stamp.start(), "proved masterchain time precedes the completed proof")
        return int(stamp[1])

    @staticmethod
    def _account_head(run, account, target):
        record = run("account_proof", f"getaccount {account} {target}")
        output = native_lines(record)
        binding = one_match(rf"\tgot account state for ({ACCOUNT.pattern}) with respect to blocks ({REFERENCE}) and ({REFERENCE})$",
                            output, "native account-to-shard binding")
        state = one_match(r"^account state is \(account$", output, "verified existing account")
        head = one_match(rf"^last transaction lt = (\d+) hash = ({HEX_DIGEST})$", output, "verified account head")
        require(binding[1].upper() == account and parse_block(binding[2], -1)[0] == target
                and binding.start() < state.start() < head.start(), "account proof named a different account or block")
        logical_time = int(head[1])
        require(0 < logical_time < 2**64 and int(head[2], 16), "account has no positive transaction head")
        shard_block, _, shard = parse_block(binding[3], 0)
        low_bit = shard & -shard
        prefix = (2**64 - 1) ^ (2 * low_bit - 1)
        require((int(account[2:18], 16) & prefix) == (shard & prefix), "reported shard cannot cover the account")
        return {"head_lt": logical_time, "head_hash": head[2].lower(), "shard_block": shard_block,
                "received_utc_ms": record["received_utc_ms"]}

    @staticmethod
    def _shard_time(run, shard_block):
        output = native_lines(run("shard_header", f"gethead {shard_block}"))
        header = one_match(rf"^block header of ({REFERENCE}) @ (\d+) lt \d+ \.\. \d+$",
                           output, "verified shard header")
        require(parse_block(header[1], 0)[0] == shard_block, "header named a different covering shard")
        return int(header[2])

    def _check_fresh(self, epoch, checked_at, label):
        delay_ms = checked_at - epoch * 1000
        if not 0 <= delay_ms <= self.max_block_age_seconds * 1000:
            raise ProofUnavailable(f"{label} is stale or ahead of the local clock")

    def certify(self, masterchain_block, accounts, *, predecessor=None, deadline_monotonic=None):
        """Certify a target and its account heads, optionally linking a durable predecessor."""
        target, sequence, _ = parse_block(masterchain_block, -1)
        require(sequence > self.checkpoint_seqno, "target must follow the adopted checkpoint")
        ancestor = {}
        if predecessor is not None:
            predecessor, predecessor_seqno, _ = parse_block(predecessor, -1)
            require(predecessor_seqno < sequence, "predecessor must have a lower masterchain height than target")
            ancestor = {"predecessor": predecessor, "predecessor_seqno": predecessor_seqno}
        accounts = tuple(islice(accounts, MAX_ACCOUNTS + 1))
        require(1 <= len(accounts) <= MAX_ACCOUNTS
                and all(isinstance(account, str) and ACCOUNT.fullmatch(account) for account in accounts),
                "expected 1 to 32 raw workchain 0 account addresses")
        accounts = tuple(account.upper() for account in accounts)
        require(len(set(accounts)) == len(accounts), "duplicate watched account")
        self._check_files()
        deadline = self._command_deadline(deadline_monotonic)
        commands = []

        def run(action, command):
            result = self._run(action, command, deadline)
            commands.append(result)
            return result

        try:
            masterchain_time = self._proof_time(run, target)
            self._check_fresh(masterchain_time, commands[-1]["received_utc_ms"], "proved masterchain block")
            if predecessor is not None:
                self._exact_proof(run, "masterchain_ancestor_proof", target, predecessor)
            heads = {account: self._account_head(run, account, target) for account in accounts}
            shard_times = {shard: self._shard_time(run, shard) for shard in sorted({x["shard_block"] for x in heads.values()})}
            checked_at = time.time_ns() // 1_000_000
            self._check_fresh(masterchain_time, checked_at, "proved masterchain block")
            for head in heads.values():
                shard_time = shard_times[head["shard_block"]]
                self._check_fresh(shard_time, checked_at, "proved covering shard")
                head.update(shard_gen_utc=shard_time, verified_through_utc=shard_time - 1)
        except ProofError as error:
            raise type(error)(str(error), [*commands, *error.commands]) from error
        return {
            "status": "certified_account_heads", "checkpoint": self.checkpoint, "source": self.source.copy(),
            "masterchain_block": target, "masterchain_seqno": sequence, "masterchain_gen_utc": masterchain_time,
            "verified_utc_ms": checked_at, "accounts": heads, "commands": commands, **ancestor,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--executable-sha256", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-source", required=True)
    parser.add_argument("--peer-index", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=int, default=20)
    parser.add_argument("--max-block-age-seconds", type=int, default=30)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--masterchain-block", help="exact target to prove")
    target.add_argument("--discover", action="store_true", help="ask the pinned peer for the target, then prove it")
    parser.add_argument("--predecessor", help="exact durable masterchain block that must precede the target")
    parser.add_argument("--account", action="append", required=True)
    args = vars(parser.parse_args())
    accounts = args.pop("account")
    target_block = args.pop("masterchain_block")
    discover = args.pop("discover")
    predecessor = args.pop("predecessor")
    try:
        client = NativeProofClient(**args)
        hint = client.discover_candidate() if discover else None
        receipt = client.certify(hint["masterchain_block"] if hint else target_block, accounts, predecessor=predecessor)
        if hint is not None:
            receipt["target_hint"] = hint
        print(json.dumps(receipt, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"ton_native_proof: {error}\n")


if __name__ == "__main__":
    main()
