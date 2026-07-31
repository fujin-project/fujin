#include "core/interop/onnx/onnx_importer.h"
#include "core/backend/cpu_backend.h"
#include "core/executor/executor.h"
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

void print_usage(const char* prog) {
    std::cerr << "Fujin CLI v0.0.1\n"
              << "Usage:\n"
              << "  " << prog << " run <model.onnx>\n"
              << "\n";
}

int run_model(const std::string& path) {
    fujin::ONNXImporter imp;
    fujin::Graph g;

    try {
        g = imp.load(path);
    } catch (const std::exception& e) {
        std::cerr << "Error loading model: " << e.what() << "\n";
        return 1;
    }

    if (!g.validate()) {
        std::cerr << "Graph validation failed\n";
        return 1;
    }

    fujin::CPUBackend backend;
    fujin::Executor exec(g, backend);
    exec.prepare();

    for (auto* in : g.inputs()) {
        in->fill(0.0f);
    }

    try {
        exec.run();
    } catch (const std::exception& e) {
        std::cerr << "Execution error: " << e.what() << "\n";
        return 1;
    }

    std::cout << "Outputs:\n";
    for (auto* out : g.outputs()) {
        std::cout << "  shape=[";
        for (size_t i = 0; i < out->shape().size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << out->shape()[i];
        }
        std::cout << "]\n";

        {
            int64_t n = out->numel();
            float* data = out->data<float>();
            std::cout << "  top-5: ";
            std::vector<std::pair<float, int64_t>> scored;
            for (int64_t i = 0; i < n; ++i) {
                scored.push_back({data[i], i});
            }
            std::sort(scored.begin(), scored.end(), [](auto& a, auto& b) {
                return a.first > b.first;
            });
            for (int k = 0; k < std::min(5, (int)scored.size()); ++k) {
                if (k > 0) std::cout << ", ";
                std::cout << scored[k].second << ":" << scored[k].first;
            }
            std::cout << "\n";
        }
    }

    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3 || std::string(argv[1]) != "run") {
        print_usage(argv[0]);
        return 1;
    }

    return run_model(argv[2]);
}
