#include <algorithm>
#include <concepts>
#include <iostream>
#include <ranges>
#include <span>
#include <vector>

template <std::integral T>
T add(T a, T b) {
    return a + b;
}

int main() {
    std::vector<int> values{3, 1, 4, 1, 5};
    std::ranges::sort(values);

    std::span<int> view(values);

    std::cout << "Fujin environment check: C++20 OK\n";
    std::cout << "add(2, 3) = " << add(2, 3) << "\n";
    std::cout << "sorted span size = " << view.size() << "\n";

    return 0;
}
