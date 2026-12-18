#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace picar {
class LineFramer {
public:
    static constexpr std::size_t max_frame_bytes = 4096;

    std::vector<std::string> feed(std::string_view data) {
        std::vector<std::string> lines;
        for (char byte : data) {
            if (byte == '\n') {
                if (buffer_.empty()) throw std::runtime_error("empty frame");
                lines.push_back(std::move(buffer_));
                buffer_.clear();
            } else {
                if (buffer_.size() >= max_frame_bytes - 1)
                    throw std::runtime_error("frame exceeds 4096 bytes");
                buffer_.push_back(byte);
            }
        }
        return lines;
    }
private:
    std::string buffer_;
};
} // namespace picar
