// src/core/kv_file_store_test.cpp - the L2 file store's durability, identity, and refusal contracts.
#include "strata/core/kv_file_store.hpp"
#include "strata/core/kv_mooncake_store.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace strata::core;

namespace {

/// The byte offset of the header's payload_offset field. The header is written by the store; the test reads the
/// field it needs instead of transcribing the whole layout. The layout is: magic 8, version 4, header_size 4,
/// session_id 8, layer 4, geometry_id 8, format_id 8, blocks_per_group 8, block_bytes 8, group_bytes 8,
/// run_count 8, max_groups 8, groups 8, entries_offset 8, payload_offset 8.
constexpr size_t kPayloadOffsetField = 8 + 4 + 4 + 8 + 4 + 8 + 8 + 8 + 8 + 8 + 8 + 8 + 8 + 8;

KvFileStore::Identity identity() {
    KvFileStore::Identity id;
    id.session_id = 42;
    id.geometry_id = 0x1111;
    id.format_id = 0x2222;
    id.layer = 0;
    id.blocks_per_group = 4;
    id.group_bytes = 4 * 64;   // four blocks of 64 bytes
    id.max_groups = 64;        // the directory's capacity
    return id;
}

std::vector<KvBlockRun> runs() { return {KvBlockRun{32}, KvBlockRun{32}}; }

KvFileStore::Identity aligned_identity() {
    KvFileStore::Identity id = identity();
    id.group_bytes = 4 * 1024;   // four blocks of 1024 bytes = 4096 (one direct alignment unit)
    return id;
}

std::vector<KvBlockRun> aligned_runs() { return {KvBlockRun{512}, KvBlockRun{512}}; }

#if !defined(_WIN32)
bool read_payload_offset(const std::string& file_path, uint64_t& payload_offset) {
    FILE* file = std::fopen(file_path.c_str(), "rb");
    if (file == nullptr) return false;
    std::fseek(file, 0, SEEK_END);
    const long size = std::ftell(file);
    if (size < (long) (kPayloadOffsetField + 8)) {
        std::fclose(file);
        return false;
    }
    std::fseek(file, (long) kPayloadOffsetField, SEEK_SET);
    const bool ok = std::fread(&payload_offset, 8, 1, file) == 1;
    std::fclose(file);
    return ok && payload_offset != 0;
}

bool check_live_fd_flags(int fd, bool expect_direct, const char* label) {
    if (fd < 0) {
        std::printf("%s descriptor is not open\n", label);
        return false;
    }
    const int fd_flags = ::fcntl(fd, F_GETFD);
    if (fd_flags < 0 || (fd_flags & FD_CLOEXEC) == 0) {
        std::printf("%s descriptor lacks FD_CLOEXEC (F_GETFD=%d)\n", label, fd_flags);
        return false;
    }
    const int fl_flags = ::fcntl(fd, F_GETFL);
    if (fl_flags < 0 || (fl_flags & O_ACCMODE) != O_RDWR) {
        std::printf("%s descriptor lacks O_RDWR (F_GETFL=%d)\n", label, fl_flags);
        return false;
    }
#if defined(O_DIRECT) && O_DIRECT != 0
    const bool has_direct = (fl_flags & O_DIRECT) == O_DIRECT;
    if (has_direct != expect_direct) {
        std::printf("%s descriptor O_DIRECT mismatch: got=%d expected=%d (F_GETFL=%d)\n",
                    label, has_direct ? 1 : 0, expect_direct ? 1 : 0, fl_flags);
        return false;
    }
#else
    (void) expect_direct;
#endif
    return true;
}
#endif

KvBlockKey key(int32_t layer, int32_t group, uint32_t epoch = 0) {
    KvBlockKey k;
    k.session_id = 42;
    k.geometry_id = 0x1111;
    k.format_id = 0x2222;
    k.layer = layer;
    k.group = group;
    k.epoch = epoch;
    return k;
}

uint64_t checksum_of(const std::vector<uint8_t>& data) {
    // The store's own function: a writer and a reader must not have two checksum implementations.
    return KvFileStore::payload_checksum(data.data(), data.size());
}

/// Every KV store must agree with the coordinator about the checksum of a
/// group: the writer hashes the bytes, the reader verifies them, and a
/// disagreement refuses every group that is ever read back.  The stores
/// therefore expose the SAME function, and this test pins that they do.
void check_one_checksum_function() {
    const std::vector<uint8_t> payload = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const uint64_t shared = kv_payload_checksum(payload.data(), payload.size());
    if (KvFileStore::payload_checksum(payload.data(), payload.size()) != shared) {
        std::printf("the file store's checksum differs from the shared one\n");
        return;
    }
    if (KvMooncakeStore::payload_checksum(payload.data(), payload.size()) != shared) {
        std::printf("the shared store's checksum differs from the shared one\n");
        return;
    }
    // A change of one byte must change the checksum.
    std::vector<uint8_t> changed = payload;
    changed[3] ^= 0x01;
    if (kv_payload_checksum(changed.data(), changed.size()) == shared) {
        std::printf("the checksum ignores a changed byte\n");
    }
}

}  // namespace

int main() {
    check_one_checksum_function();
    const std::string path = "/tmp/strata-kv-file-store-test.bin";
    std::remove(path.c_str());

    // 1. A group is written whole, read back, and is byte-identical.
    {
        KvFileStore store;
        std::string error;
        if (!store.open(path, identity(), runs(), error)) { std::printf("open failed: %s\n", error.c_str()); return 1; }

        std::vector<uint8_t> payload(256, 0);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t) (i * 7 + 3);
        KvBlockPut put;
        put.key = key(0, 0);
        put.src = payload.data();
        put.bytes = payload.size();
        put.checksum = checksum_of(payload);
        if (!store.put(put, error)) { std::printf("put failed: %s\n", error.c_str()); return 2; }
        if (!store.contains(key(0, 0))) return 3;

        std::vector<uint8_t> out(256, 0);
        KvBlockRequest request;
        request.key = key(0, 0);
        request.dst = out.data();
        request.offset = 0;
        request.bytes = out.size();
        if (!store.get(request, error)) { std::printf("get failed: %s\n", error.c_str()); return 4; }
        if (out != payload) return 5;
        if (store.writes() != 1 || store.reads() != 1) return 6;

        // 2. A key of another epoch is absent: a rewind must not read the old bytes as current data.
        if (store.contains(key(0, 0, 1))) return 7;
        KvBlockRequest stale = request;
        stale.key = key(0, 0, 1);
        if (store.get(stale, error)) { std::printf("a stale epoch was served: %s\n", error.c_str()); return 8; }

        // 3. A key of another geometry is absent.
        KvBlockKey other = key(0, 0);
        other.geometry_id = 0x9999;
        if (store.contains(other)) return 9;

        // 4. A partial read is refused: the checksum covers the whole group, so a partial read cannot be
        //    verified and an unverifiable read is the torn read the valid marker exists to prevent.
        KvBlockRequest past = request;
        past.offset = 200;
        past.bytes = 100;
        if (store.get(past, error)) return 10;
        KvBlockRequest oversize = request;
        oversize.bytes = 100000;
        if (store.get(oversize, error)) return 15;

        // 5. A put that is not one whole group is refused.
        KvBlockPut partial = put;
        partial.bytes = 100;
        if (store.put(partial, error)) return 11;

        // 6. An invalidated group is absent.
        if (!store.invalidate(key(0, 0), error)) return 12;
        if (store.contains(key(0, 0))) return 13;
        if (store.get(request, error)) return 14;
    }

    // 7. The store reopens and keeps its groups, and a store of another identity is rewritten rather than reused.
    {
        KvFileStore store;
        std::string error;
        if (!store.open(path, identity(), runs(), error)) { std::printf("reopen failed: %s\n", error.c_str()); return 20; }
        // The group was invalidated, so it is absent after the reopen.
        if (store.contains(key(0, 0))) return 21;

        std::vector<uint8_t> payload(256, 0x5a);
        KvBlockPut put;
        put.key = key(0, 2);
        put.src = payload.data();
        put.bytes = payload.size();
        put.checksum = checksum_of(payload);
        if (!store.put(put, error)) return 22;
        store.close();

        KvFileStore again;
        if (!again.open(path, identity(), runs(), error)) return 23;
        if (!again.contains(key(0, 2))) return 24;   // the group survived the reopen
        std::vector<uint8_t> out(256, 0);
        KvBlockRequest request;
        request.key = key(0, 2);
        request.dst = out.data();
        request.offset = 0;
        request.bytes = out.size();
        if (!again.get(request, error)) return 25;
        if (out != payload) return 26;

        // The file has one writer at a time, so this store gives the file back before the next one takes it.
        again.close();

        // A store of another geometry does not reuse the file's bytes: it rewrites them.
        KvFileStore::Identity other = identity();
        other.geometry_id = 0x7777;
        KvFileStore rewritten;
        if (!rewritten.open(path, other, runs(), error)) return 27;
        if (rewritten.contains(key(1, 2))) return 28;   // the other geometry's groups are gone
    }

    // 8. A corrupted payload is refused, not served.
    {
        KvFileStore store;
        std::string error;
        if (!store.open(path, identity(), runs(), error)) return 30;
        std::vector<uint8_t> payload(256, 0x11);
        KvBlockPut put;
        put.key = key(0, 0);
        put.src = payload.data();
        put.bytes = payload.size();
        put.checksum = checksum_of(payload);
        if (!store.put(put, error)) return 31;
        store.close();

        // Corrupt the payload area on disk, leaving the marker set: a reader must refuse the group.
        FILE* file = std::fopen(path.c_str(), "r+b");
        if (file == nullptr) return 32;
        std::fseek(file, 0, SEEK_END);
        const long size = std::ftell(file);
        std::fseek(file, 0, SEEK_SET);
        std::vector<uint8_t> header((size_t) size, 0);
        if (std::fread(header.data(), 1, header.size(), file) != header.size()) return 33;
        // The payload starts after the header and the group directory, aligned to 4096. The offset is read from
        // the header's own field, so the test does not carry a second copy of the layout.
        uint64_t payload_offset = 0;
        std::memcpy(&payload_offset, header.data() + kPayloadOffsetField, 8);
        if (payload_offset == 0 || payload_offset + 16 > header.size()) return 38;
        header[(size_t) payload_offset + 5] ^= 0xff;
        std::fseek(file, 0, SEEK_SET);
        if (std::fwrite(header.data(), 1, header.size(), file) != header.size()) return 34;
        std::fclose(file);

        // The header's own checksum does not cover the payload, so the file reopens and the CORRUPTED GROUP is
        // the thing that is refused: the corruption is in the payload, not in the header.
        KvFileStore reopened;
        if (!reopened.open(path, identity(), runs(), error)) { std::printf("reopen failed: %s\n", error.c_str()); return 35; }
        std::vector<uint8_t> out(256, 0);
        KvBlockRequest request;
        request.key = key(0, 0);
        request.dst = out.data();
        request.offset = 0;
        request.bytes = out.size();
        if (reopened.get(request, error)) { std::printf("a corrupt group was served: %s\n", error.c_str()); return 36; }
        if (reopened.checksum_errors() != 1) return 37;
    }

    // 9. The store has ONE writer. A second open of the same file is refused with the path in the message,
    //    and the first store's close gives the file back.
    {
        const std::string locked = "/tmp/strata-kv-file-store-lock-test.bin";
        std::remove(locked.c_str());
        KvFileStore first;
        std::string error;
        if (!first.open(locked, identity(), runs(), error)) {
            std::printf("the locked open failed: %s\n", error.c_str());
            return 40;
        }
        KvFileStore second;
        std::string second_error;
        if (second.open(locked, identity(), runs(), second_error)) {
            std::printf("a second writer was let into the same file\n");
            return 41;
        }
        if (second_error.find(locked) == std::string::npos) {
            std::printf("the refusal does not name the path: %s\n", second_error.c_str());
            return 42;
        }
        if (second_error.find("another writer") == std::string::npos) {
            std::printf("the refusal does not say that another writer has it: %s\n", second_error.c_str());
            return 43;
        }
        // The first store gives the file back when it closes.
        first.close();
        KvFileStore third;
        if (!third.open(locked, identity(), runs(), error)) {
            std::printf("the open after the close failed: %s\n", error.c_str());
            return 44;
        }
        third.close();
        std::remove(locked.c_str());
    }

    // 10. A group whose payload is not whole on disk is refused: the read cannot hand back the group's bytes.
#if !defined(_WIN32)
    {
        const std::string partial = "/tmp/strata-kv-file-store-partial-test.bin";
        std::remove(partial.c_str());
        KvFileStore store;
        std::string error;
        if (!store.open(partial, identity(), runs(), error)) {
            std::printf("the partial open failed: %s\n", error.c_str());
            return 50;
        }
        std::vector<uint8_t> payload(256, 0x33);
        KvBlockPut put;
        put.key = key(0, 0);
        put.src = payload.data();
        put.bytes = payload.size();
        put.checksum = checksum_of(payload);
        if (!store.put(put, error)) {
            std::printf("the partial put failed: %s\n", error.c_str());
            return 51;
        }
        store.close();

        // Cut the file in the middle of the group's payload. The group's marker is set, but the bytes the
        // checksum covers are not there, so the group must be absent, not served.
        uint64_t payload_offset = 0;
        {
            FILE* file = std::fopen(partial.c_str(), "r+b");
            if (file == nullptr) return 52;
            std::fseek(file, 0, SEEK_END);
            const long size = std::ftell(file);
            std::fseek(file, 0, SEEK_SET);
            std::vector<uint8_t> header((size_t) size, 0);
            if (std::fread(header.data(), 1, header.size(), file) != header.size()) return 53;
            std::memcpy(&payload_offset, header.data() + kPayloadOffsetField, 8);
            std::fclose(file);
        }
        if (payload_offset == 0) return 54;
        if (::truncate(partial.c_str(), (off_t) (payload_offset + 128)) != 0) return 55;

        KvFileStore reopened;
        if (!reopened.open(partial, identity(), runs(), error)) {
            std::printf("the partial reopen failed: %s\n", error.c_str());
            return 56;
        }
        std::vector<uint8_t> out(256, 0);
        KvBlockRequest request;
        request.key = key(0, 0);
        request.dst = out.data();
        request.offset = 0;
        request.bytes = out.size();
        if (reopened.get(request, error)) {
            std::printf("a group that is not whole on disk was served\n");
            return 57;
        }
        std::remove(partial.c_str());
    }
#endif

    // 11. The direct path is opt-in: asked for on this host, the store opens and says what it did.
#if !defined(_WIN32)
    {
        const std::string direct_path = "/tmp/strata-kv-file-store-direct-test.bin";
        std::remove(direct_path.c_str());
        ::setenv("STRATA_KV_STORE_DIRECT", "1", 1);
        KvFileStore store;
        std::string error;
        const bool opened = store.open(direct_path, identity(), runs(), error);
        ::unsetenv("STRATA_KV_STORE_DIRECT");
        if (!opened) {
            std::printf("the direct open failed: %s\n", error.c_str());
            return 60;
        }
        if (store.mode_note().empty()) {
            std::printf("the store did not say which mode it is in\n");
            return 61;
        }
#ifndef O_DIRECT
        // This host has no O_DIRECT, so the store must have fallen back and said why.
        if (store.direct()) {
            std::printf("the store claims a direct path on a host without O_DIRECT\n");
            return 62;
        }
        if (store.mode_note().find("buffered I/O (") != 0 ||
            store.mode_note().find("O_DIRECT") == std::string::npos) {
            std::printf("the fallback reason is not retrievable: %s\n", store.mode_note().c_str());
            return 63;
        }
#endif
        // Whatever the mode is, the store still serves a group.
        std::vector<uint8_t> payload(256, 0x77);
        KvBlockPut put;
        put.key = key(0, 0);
        put.src = payload.data();
        put.bytes = payload.size();
        put.checksum = checksum_of(payload);
        if (!store.put(put, error)) {
            std::printf("the direct put failed: %s\n", error.c_str());
            return 64;
        }
        std::vector<uint8_t> out(256, 0);
        KvBlockRequest request;
        request.key = key(0, 0);
        request.dst = out.data();
        request.offset = 0;
        request.bytes = out.size();
        if (!store.get(request, error)) {
            std::printf("the direct get failed: %s\n", error.c_str());
            return 65;
        }
        if (out != payload) return 66;
        store.close();
        std::remove(direct_path.c_str());
    }
#endif

    // 12. With the direct path off, the open flags are the expression they were before it existed.
#if !defined(_WIN32)
    {
        KvFileStore store;
        std::string error;
        if (!store.open(path, identity(), runs(), error)) {
            std::printf("the buffered open failed: %s\n", error.c_str());
            return 70;
        }
        if (store.direct()) {
            std::printf("the store took the direct path without being asked\n");
            return 71;
        }
        if (store.buffered_open_flags() != (O_RDWR | O_CREAT | O_CLOEXEC)) {
            std::printf("the open flags changed: %d\n", store.buffered_open_flags());
            return 72;
        }
        if (store.direct_fd() != -1) {
            std::printf("unexpected direct descriptor when direct mode is off: %d\n", store.direct_fd());
            return 73;
        }
        if (!check_live_fd_flags(store.buffered_fd(), false, "buffered")) return 74;
        store.close();
    }
#endif

    // 13. A 4096-byte aligned group exercises the real direct path when O_DIRECT exists, and falls back with
    //     a recorded reason when O_DIRECT is absent. Both descriptors' flags are read from the live fds.
#if !defined(_WIN32)
    {
        const std::vector<std::string> candidates = {
            "/tmp/strata-kv-file-store-direct-4096-test.bin",
            "/var/tmp/strata-kv-file-store-direct-4096-test.bin",
            "strata-kv-file-store-direct-4096-test.bin",
        };
        std::string direct_path = candidates.front();
        KvFileStore store;
        std::string error;
#if defined(O_DIRECT) && O_DIRECT != 0
        bool opened = false;
        for (const std::string& candidate : candidates) {
            std::remove(candidate.c_str());
            ::setenv("STRATA_KV_STORE_DIRECT", "1", 1);
            opened = store.open(candidate, aligned_identity(), aligned_runs(), error);
            ::unsetenv("STRATA_KV_STORE_DIRECT");
            if (!opened) {
                std::printf("the 4096-byte direct open failed: %s\n", error.c_str());
                std::remove(candidate.c_str());
                return 80;
            }
            direct_path = candidate;
            if (store.direct()) break;
            if (store.mode_note().find("the filesystem refused a direct descriptor") == std::string::npos) {
                break;
            }
            store.close();
            std::remove(candidate.c_str());
        }
        if (!store.direct() &&
            store.mode_note().find("the filesystem refused a direct descriptor") != std::string::npos) {
            std::printf("SKIP: direct-mode fcntl descriptor check skipped (%s)\n", store.mode_note().c_str());
        } else {
            if (!store.direct() || store.mode_note() != "direct I/O") {
                std::printf("expected direct mode for 4096-byte group, got direct=%d note=%s\n",
                            store.direct() ? 1 : 0, store.mode_note().c_str());
                std::remove(direct_path.c_str());
                return 81;
            }
            if (store.direct_fd() == store.buffered_fd()) {
                std::printf("direct and buffered descriptors must be distinct\n");
                std::remove(direct_path.c_str());
                return 82;
            }
            if (!check_live_fd_flags(store.buffered_fd(), false, "buffered")) {
                std::remove(direct_path.c_str());
                return 83;
            }
            if (!check_live_fd_flags(store.direct_fd(), true, "direct")) {
                std::remove(direct_path.c_str());
                return 84;
            }
        }
#else
        std::remove(direct_path.c_str());
        ::setenv("STRATA_KV_STORE_DIRECT", "1", 1);
        const bool opened = store.open(direct_path, aligned_identity(), aligned_runs(), error);
        ::unsetenv("STRATA_KV_STORE_DIRECT");
        if (!opened) {
            std::printf("the 4096-byte direct open failed: %s\n", error.c_str());
            return 80;
        }
        if (store.direct() || store.direct_fd() != -1) {
            std::printf("direct mode must be off without O_DIRECT (direct=%d direct_fd=%d)\n",
                        store.direct() ? 1 : 0, store.direct_fd());
            std::remove(direct_path.c_str());
            return 81;
        }
        if (store.mode_note().find("buffered I/O (") != 0 ||
            store.mode_note().find("O_DIRECT") == std::string::npos) {
            std::printf("missing O_DIRECT fallback reason: %s\n", store.mode_note().c_str());
            std::remove(direct_path.c_str());
            return 82;
        }
        if (!check_live_fd_flags(store.buffered_fd(), false, "buffered")) {
            std::remove(direct_path.c_str());
            return 83;
        }
        std::puts("SKIP: direct-mode fcntl descriptor check requires Linux O_DIRECT (this host has no O_DIRECT)");
#endif
        std::vector<uint8_t> payload(4096, 0);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t) (i * 13 + 5);
        KvBlockPut put;
        put.key = key(0, 0);
        put.src = payload.data();
        put.bytes = payload.size();
        put.checksum = checksum_of(payload);
        if (!store.put(put, error)) {
            std::printf("the 4096-byte direct put failed: %s\n", error.c_str());
            std::remove(direct_path.c_str());
            return 85;
        }
        std::vector<uint8_t> out(4096, 0);
        KvBlockRequest request;
        request.key = key(0, 0);
        request.dst = out.data();
        request.offset = 0;
        request.bytes = out.size();
        if (!store.get(request, error)) {
            std::printf("the 4096-byte direct get failed: %s\n", error.c_str());
            std::remove(direct_path.c_str());
            return 86;
        }
        if (out != payload) {
            std::remove(direct_path.c_str());
            return 87;
        }
        store.close();
        std::remove(direct_path.c_str());
    }
#endif

    // 14. A truncated group read with stale errno = EINVAL reports a short read (not EINVAL) and leaves the
    //     store's mode unchanged. Run for both the 256-byte buffered geometry and the 4096-byte direct geometry.
#if !defined(_WIN32)
    for (int variant = 0; variant < 2; ++variant) {
        const bool use_aligned = variant == 1;
        const KvFileStore::Identity id = use_aligned ? aligned_identity() : identity();
        const std::vector<KvBlockRun> r = use_aligned ? aligned_runs() : runs();
        const std::string trunc_path = use_aligned ? "/tmp/strata-kv-file-store-trunc-4096.bin"
                                                   : "/tmp/strata-kv-file-store-trunc-256.bin";
        std::remove(trunc_path.c_str());
        {
            KvFileStore writer;
            std::string error;
            if (!writer.open(trunc_path, id, r, error)) return 90;
            std::vector<uint8_t> payload((size_t) id.group_bytes, 0x42);
            KvBlockPut put;
            put.key = key(0, 0);
            put.src = payload.data();
            put.bytes = payload.size();
            put.checksum = checksum_of(payload);
            if (!writer.put(put, error)) return 91;
            writer.close();
        }
        uint64_t payload_offset = 0;
        if (!read_payload_offset(trunc_path, payload_offset)) return 92;
        if (::truncate(trunc_path.c_str(), (off_t) (payload_offset + id.group_bytes / 2)) != 0) return 93;

        KvFileStore reopened;
        std::string error;
        if (use_aligned) ::setenv("STRATA_KV_STORE_DIRECT", "1", 1);
        const bool opened = reopened.open(trunc_path, id, r, error);
        if (use_aligned) ::unsetenv("STRATA_KV_STORE_DIRECT");
        if (!opened) return 94;

        const bool mode_before = reopened.direct();
        const std::string note_before = reopened.mode_note();
        std::vector<uint8_t> out((size_t) id.group_bytes, 0);
        KvBlockRequest request;
        request.key = key(0, 0);
        request.dst = out.data();
        request.offset = 0;
        request.bytes = out.size();

        errno = EINVAL;
        if (reopened.get(request, error)) {
            std::printf("truncated group read unexpectedly succeeded\n");
            std::remove(trunc_path.c_str());
            return 95;
        }
        if (error.find("short read") == std::string::npos) {
            std::printf("truncated group read did not report short read: %s\n", error.c_str());
            std::remove(trunc_path.c_str());
            return 96;
        }
        if (error.find(std::strerror(EINVAL)) != std::string::npos) {
            std::printf("truncated group read leaked stale EINVAL: %s\n", error.c_str());
            std::remove(trunc_path.c_str());
            return 97;
        }
        if (reopened.direct() != mode_before || reopened.mode_note() != note_before) {
            std::printf("truncated group read changed mode: before=(%d, %s) after=(%d, %s)\n",
                        mode_before ? 1 : 0, note_before.c_str(),
                        reopened.direct() ? 1 : 0, reopened.mode_note().c_str());
            std::remove(trunc_path.c_str());
            return 98;
        }
        reopened.close();
        std::remove(trunc_path.c_str());
    }
#endif

    std::remove(path.c_str());
    std::puts("kv file store: OK");
    return 0;
}
