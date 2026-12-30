// Exercise the production v1 directory reader without loading tensor data.
#include "../src/weights.cu"

namespace inkling {
namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using Directory = std::vector<IbinEntry>;

IbinEntry& tensor(Directory& entries, const char* name) {
    auto it = std::find_if(entries.begin(), entries.end(),
                           [&](const auto& e) { return std::strcmp(e.name, name) == 0; });
    require(it != entries.end(), "Missing fixture entry");
    return *it;
}

void check_directory(const IbinHeader& hdr, Directory entries) {
    uint64_t end[2] = {};
    IbinTable table;
    require(index_ibin(hdr, entries, false, table, end), "Target directory rejected");
    require(end[1] >= size_t(201024) * 2304 * 2, "Target embedding was truncated");
    if (hdr.has_draft) {
        IbinTable full;
        require(index_ibin(hdr, entries, true, full, end), "Draft directory rejected");
        require(end[1] >= size_t(201024) * (2304 + 256) * 2, "Markov embedding was truncated");
    }
}

void check_adapter_tensor(int start, int end, bool indexed, bool readable) {
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), &std::fclose);
    require(bool(file), "Cannot create adapter fixture");
    const std::string header = R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[)" +
        std::to_string(start) + "," + std::to_string(end) + "]}}";
    uint64_t len = header.size();
    const float value = 1.25f;
    std::fwrite(&len, sizeof len, 1, file.get());
    std::fwrite(header.data(), 1, len, file.get());
    std::fwrite(&value, sizeof value, 1, file.get());
    require(!std::fflush(file.get()), "Cannot flush adapter fixture");
    SafetensorsLoader loader;
    require(loader.open_single_file("/proc/self/fd/" + std::to_string(fileno(file.get()))) == indexed,
            "Adapter offset validation");
    if (!indexed) return;
    std::vector<float> out;
    require(read_tensor_f32(loader, loader.require("x"), out) == readable, "Adapter size validation");
    if (readable) require(out.size() == 1 && out.front() == value, "Adapter data mismatch");
}

void exercise() {
    check_adapter_tensor(0, 4, true, true);
    check_adapter_tensor(0, 2, true, false);
    check_adapter_tensor(2, 1, false, false);
    check_adapter_tensor(0, 5, false, false);
    InklingWeights layout;
    IbinHeader hdr{};
    std::memcpy(hdr.magic, IBIN_MAGIC, 8);
    hdr.version = IBIN_VERSION;
    hdr.has_draft = 1;
    Directory entries;
    visit_ibin_weights(layout, true, [&](auto*& field, const std::string& name,
                                         size_t count, int arena = 0) {
        auto& e = entries.emplace_back();
        std::snprintf(e.name, sizeof(e.name), "%s", name.c_str());
        auto& cursor = arena ? hdr.host_uva_bytes : hdr.gpu_arena_bytes;
        e.arena = arena;
        e.offset = cursor;
        e.byte_size = count * sizeof(*field);
        cursor = align_up(cursor + e.byte_size);
    });
    require(entries.size() == 593 && hdr.gpu_arena_bytes == 17823924480ULL &&
            hdr.host_uva_bytes == 1029242880ULL, "Unexpected Inkling v1 layout");
    hdr.num_entries = entries.size();
    hdr.data_offset = align_up(sizeof(hdr) + entries.size() * sizeof(IbinEntry), 4096);
    const uint64_t size = hdr.data_offset + hdr.gpu_arena_bytes + hdr.host_uva_bytes;
    require(valid_ibin_header(hdr, size), "Valid v1 header rejected");
    require(!valid_ibin_header(hdr, size - 1), "Truncated host arena accepted");
    auto corrupt = hdr;
    corrupt.gpu_arena_bytes = UINT64_MAX;
    require(!valid_ibin_header(corrupt, size), "Wrapped GPU arena accepted");
    corrupt = hdr;
    corrupt.data_offset = sizeof(hdr) + entries.size() * sizeof(IbinEntry) - 1;
    require(!valid_ibin_header(corrupt, size), "Directory inside GPU arena accepted");
    std::reverse(entries.begin(), entries.end());
    check_directory(hdr, entries);
    // Interleave equal-sized target and draft tensors. The retained arena
    // must still cover the target even when it follows a skipped record.
    auto& target = tensor(entries, "embed_norm");
    std::swap(target.offset, tensor(entries, "D.norm").offset);
    uint64_t end[2] = {};
    IbinTable table;
    auto ordered = entries;
    require(index_ibin(hdr, ordered, false, table, end) &&
            end[0] == target.offset + target.byte_size && end[1] == 926318592ULL,
            "Incorrect target-only arena extent");

    auto reject = [&](const char* name, auto mutate) {
        auto bad = entries;
        mutate(tensor(bad, name));
        for (bool draft : {false, true}) {
            IbinTable invalid;
            uint64_t sizes[2] = {};
            require(!index_ibin(hdr, bad, draft, invalid, sizes), name);
        }
    };
    for (const char* name : {"embed", "D.mw1", "L23.w2s", "L0.w13", "D.rnns"})
        reject(name, [](auto& e) { --e.byte_size; });
    reject("D.rnns", [&](auto& e) { e.offset = tensor(entries, "L0.qkvr").offset + 256; });
    // D.falpha has 192 bytes of trailing padding. These errors don't overlap another tensor.
    reject("D.falpha", [](auto& e) { ++e.offset; });
    reject("D.falpha", [](auto& e) { ++e.byte_size; });
    reject("D.mw1", [](auto& e) { e.offset = 0; });
    reject("D.mw1", [](auto& e) { e.arena = 2; });
    reject("embed", [](auto& e) { e.byte_size = UINT64_MAX; });
    reject("D.rnns", [](auto& e) { std::strcpy(e.name, "D.norm"); });
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [](const auto& e) { return e.name[0] == 'D'; }), entries.end());
    hdr.has_draft = 0;
    check_directory(hdr, entries);
}

} // namespace
} // namespace inkling

int main(int argc, char** argv) try {
    using namespace inkling;
    require(argc <= 2, "Usage: test_ibin [PACK.ibin]");
    exercise();
    if (argc == 2) {
        std::ifstream in(argv[1], std::ios::binary);
        IbinHeader hdr{};
        require(bool(in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) &&
                valid_ibin_header(hdr, std::filesystem::file_size(argv[1])), "Invalid v1 header");
        Directory entries(hdr.num_entries);
        require(bool(in.read(reinterpret_cast<char*>(entries.data()), entries.size() * sizeof(IbinEntry))),
                "Short directory");
        check_directory(hdr, entries);
    }
    std::puts("Inkling ibin extents, aliases and draft trimming PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
