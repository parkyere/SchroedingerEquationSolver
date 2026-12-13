// RED. Layout X-fastest -- load-bearing for the 3D FFT and GPU volume upload.


#include <gtest/gtest.h>
import ses.grid;

namespace {

using ses::Grid1D;
using ses::Grid3D;

// Distinct axis sizes so any axis mix-up changes the answer.
const Grid3D kGrid{Grid1D{0.0, 8.0, 16}, Grid1D{0.0, 4.0, 8}, Grid1D{-1.0, 1.0, 4}};

TEST(Grid3D, SizeIsProductOfAxes) {
    EXPECT_EQ(kGrid.size(), 16 * 8 * 4);
}

TEST(Grid3D, FlatIndexIsXFastest) {
    EXPECT_EQ(kGrid.flat(0, 0, 0), 0);
    EXPECT_EQ(kGrid.flat(1, 0, 0) - kGrid.flat(0, 0, 0), 1);
    EXPECT_EQ(kGrid.flat(0, 1, 0) - kGrid.flat(0, 0, 0), 16);
    EXPECT_EQ(kGrid.flat(0, 0, 1) - kGrid.flat(0, 0, 0), 16 * 8);
    EXPECT_EQ(kGrid.flat(15, 7, 3), 16 * 8 * 4 - 1);
}

TEST(Grid3D, CellVolumeIsProductOfSpacings) {
    // h = (0.5, 0.5, 0.5) -> exact 0.125.
    EXPECT_EQ(kGrid.cell_volume(), 0.125);
    // h = (0.5, 0.25, 0.125): each axis contributes its own spacing.
    const Grid3D uneven{Grid1D{0.0, 8.0, 16}, Grid1D{0.0, 2.0, 8}, Grid1D{0.0, 0.5, 4}};
    EXPECT_EQ(uneven.cell_volume(), 0.015625);
}

TEST(Grid3D, AxisCoordsComeFromAxisGrids) {
    EXPECT_EQ(kGrid.x.coord(3), 1.5);
    EXPECT_EQ(kGrid.y.coord(2), 1.0);
    EXPECT_EQ(kGrid.z.coord(1), -0.5);
}

}  // namespace
