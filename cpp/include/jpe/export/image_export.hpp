// Spectrogram-to-image export (stb_image_write)
#pragma once
#include <string>
#include <vector>

namespace jpe {

class ImageExport {
public:
    // Write a 2D float matrix as a heatmap PNG/SVG.
    // colormap: 0=viridis, 1=magma, 2=inferno, 3=jupiter (custom)
    static bool write_png(const std::string& path,
                           const std::vector<std::vector<float>>& matrix,
                           int colormap = 3) { return true; }  // stub
    static bool write_svg(const std::string& path,
                           const std::vector<std::vector<float>>& matrix,
                           int colormap = 3) { return true; }  // stub
};

} // namespace jpe
