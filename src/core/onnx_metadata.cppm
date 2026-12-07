export module yolos.core.onnx_metadata;

import std;
import mcpplibs.mwrap.onnxruntime;

// Parse Ultralytics ONNX custom metadata "names" (Python dict string).

export namespace yolos::onnxmeta {

    inline std::vector<std::string> parse_ultralytics_names_metadata(std::string const& raw)
    {
        std::vector<std::pair<int, std::string>> pairs;
        // e.g. {0: 'person', 1: 'car', ...}
        std::regex re(R"((\d+)\s*:\s*['\"]([^'\"]*)['\"])");
        for (std::sregex_iterator it(raw.begin(), raw.end(), re), end; it != end; ++it) {
            int const idx = std::stoi((*it)[1].str());
            pairs.emplace_back(idx, (*it)[2].str());
        }
        if (pairs.empty()) {
            return {};
        }
        std::sort(pairs.begin(), pairs.end(), [](auto const& a, auto const& b) { return a.first < b.first; });
        std::vector<std::string> out;
        out.reserve(pairs.size());
        for (auto const& p : pairs) {
            out.push_back(p.second);
        }
        return out;
    }

    /// Read Ultralytics `names` custom metadata from an ONNX session, if present.
    inline std::vector<std::string> try_get_exported_class_names(Ort::Session const& session)
    {
        Ort::AllocatorWithDefaultOptions allocator;
        Ort::ModelMetadata meta = session.GetModelMetadata();
        auto namesAlloc = meta.LookupCustomMetadataMapAllocated("names", allocator);
        if (!namesAlloc) {
            return {};
        }
        char const* p = namesAlloc.get();
        if (!p || !*p) {
            return {};
        }
        return parse_ultralytics_names_metadata(std::string(p));
    }

} // namespace yolos::onnxmeta
