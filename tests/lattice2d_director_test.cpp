// Lattice2DDirectorBase contracts, seen through the carpet scene (its Refire is
// the one launch that blanks the plane).

#include <gtest/gtest.h>

#include <algorithm>

import ses.scenario.carpet1d_director;
import ses.vec;

namespace {

double relief_top(const ses_shell::Carpet1DDirector& d) {
    double top = 0.0;
    for (const ses::Vec3d& v : d.mesh().vertices) {
        top = std::max(top, v.z);
    }
    return top;
}

// A blank plane is a flat sheet, not "nothing to redraw": a Refire while
// paused left the old carpet on screen under t = 0.
TEST(Lattice2DDirector, BlankPlaneReplacesTheOldRelief) {
    ses_shell::Carpet1DDirector d;
    d.tick();
    d.run_frame();
    ASSERT_TRUE(d.take_mesh_dirty());
    ASSERT_GT(relief_top(d), 0.0);
    d.carpet()->refire();
    d.run_frame();  // paused: no tick
    EXPECT_TRUE(d.take_mesh_dirty());
    EXPECT_EQ(relief_top(d), 0.0);
}

}  // namespace
