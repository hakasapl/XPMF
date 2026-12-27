#include "ShelterMap.hpp"

#include "PCH.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace XPMF;

namespace {

/**
 * @brief Floor division; C++ division truncates toward zero, and half the world has negative coordinates
 */
auto floorDiv(int value,
              int divisor) -> int
{
    const int quotient = value / divisor;
    return (value % divisor != 0 && (value < 0) != (divisor < 0)) ? quotient - 1 : quotient;
}

auto nodeIndex(int localX,
               int localY) -> std::size_t
{
    return (static_cast<std::size_t>(localY) * static_cast<std::size_t>(ShelterMap::K_NODES))
        + static_cast<std::size_t>(localX);
}

/**
 * @brief Gradient noise (Perlin's) at a point of a unit lattice, about -0.7..0.7: each lattice
 * point gets one of eight directions from a hash of its coordinates, and the dot products
 * with them are blended with the quintic fade
 *
 * @param seed Picks an independent pattern
 */
auto gradientNoise(float x,
                   float y,
                   std::uint32_t seed) -> float
{
    constexpr float DIAGONAL = 0.70710678F;
    constexpr std::array<std::array<float, 2>, 8> DIRECTIONS {{{1.0F, 0.0F},
                                                               {DIAGONAL, DIAGONAL},
                                                               {0.0F, 1.0F},
                                                               {-DIAGONAL, DIAGONAL},
                                                               {-1.0F, 0.0F},
                                                               {-DIAGONAL, -DIAGONAL},
                                                               {0.0F, -1.0F},
                                                               {DIAGONAL, -DIAGONAL}}};
    const float floorX = std::floor(x);
    const float floorY = std::floor(y);
    const auto cornerX = static_cast<std::int32_t>(floorX);
    const auto cornerY = static_cast<std::int32_t>(floorY);
    const float fractionX = x - floorX;
    const float fractionY = y - floorY;
    const auto gradient = [&](std::int32_t offsetX, std::int32_t offsetY) -> float {
        // A 32 bit integer hash of the lattice point (murmur's finalizer over a mix of the two)
        auto hash = (static_cast<std::uint32_t>(cornerX + offsetX) * 0x8DA6B343U)
            ^ (static_cast<std::uint32_t>(cornerY + offsetY) * 0xD8163841U) ^ seed;
        hash ^= hash >> 16U;
        hash *= 0x85EBCA6BU;
        hash ^= hash >> 13U;
        hash *= 0xC2B2AE35U;
        hash ^= hash >> 16U;
        const auto& direction = DIRECTIONS.at(hash & 7U);
        return (direction[0] * (fractionX - static_cast<float>(offsetX)))
            + (direction[1] * (fractionY - static_cast<float>(offsetY)));
    };
    const auto quintic = [](float t) -> float { return t * t * t * ((t * ((t * 6.0F) - 15.0F)) + 10.0F); };
    const float blendX = quintic(fractionX);
    const float blendY = quintic(fractionY);
    const float south = std::lerp(gradient(0, 0), gradient(1, 0), blendX);
    const float north = std::lerp(gradient(0, 1), gradient(1, 1), blendX);
    return std::lerp(south, north, blendY);
}

/**
 * @brief Calls visit(nodeX, nodeY) for every node at Chebyshev distance `ring` from a node: the
 * whole perimeter of the square, each node once
 */
template <typename Visit>
void forEachOnRing(int centerX,
                   int centerY,
                   int ring,
                   const Visit& visit)
{
    if (ring == 0) {
        visit(centerX, centerY);
        return;
    }
    for (int offset = -ring; offset <= ring; ++offset) {
        visit(centerX + offset, centerY - ring);
        visit(centerX + offset, centerY + ring);
    }
    for (int offset = -ring + 1; offset <= ring - 1; ++offset) {
        visit(centerX - ring, centerY + offset);
        visit(centerX + ring, centerY + offset);
    }
}

} // namespace

ShelterMap::Tops::Tops(Heights heights)
    : nodes(std::move(heights))
    , groups(static_cast<std::size_t>(K_GROUPS) * K_GROUPS,
             Range {.lowest = std::numeric_limits<float>::max(),
                    .highest = K_NOTHING})
{
    for (int nodeY = 0; nodeY < K_CELLS; ++nodeY) {
        for (int nodeX = 0; nodeX < K_CELLS; ++nodeX) {
            const float top = nodes[nodeIndex(nodeX, nodeY)];
            Range& range = groups[(static_cast<std::size_t>(nodeY / K_GROUP) * K_GROUPS)
                                  + static_cast<std::size_t>(nodeX / K_GROUP)];
            range.lowest = std::min(range.lowest, top);
            range.highest = std::max(range.highest, top);
        }
    }
}

auto ShelterMap::swing(float x,
                       float y) -> float
{
    // The main octave and one at a little under half its wavelength, weighted 2:1, both seeded
    // apart. Gradient noise keeps close to 0 (a spread of a sixth of its range), so the sum is
    // stretched until its spread is about half of -1..1, through a tanh rather than a clamp: each
    // wave reaches out as far as its own bump does, the largest close to the full swing, and none
    // is flattened against it
    constexpr float FINE_RATIO = 2.3F;
    constexpr float MAIN_WEIGHT = 2.0F / 3.0F;
    constexpr float FINE_WEIGHT = 1.0F / 3.0F;
    constexpr float GAIN = 3.5F;
    constexpr std::uint32_t MAIN_SEED = 0x5EED0001U;
    constexpr std::uint32_t FINE_SEED = 0x5EED0002U;
    const float mainX = x / K_SWING_WAVELENGTH;
    const float mainY = y / K_SWING_WAVELENGTH;
    const float value = (MAIN_WEIGHT * gradientNoise(mainX, mainY, MAIN_SEED))
        + (FINE_WEIGHT * gradientNoise(mainX * FINE_RATIO, mainY * FINE_RATIO, FINE_SEED));
    return std::tanh(value * GAIN);
}

void ShelterMap::rasterize(std::array<Layer,
                                      K_BLOCK_CELLS>& layers,
                           const RE::NiPoint3& first,
                           const RE::NiPoint3& second,
                           const RE::NiPoint3& third)
{
    // Twice the signed area of the triangle's footprint; a wall has none and covers no column
    const float denominator
        = ((second.y - third.y) * (first.x - third.x)) + ((third.x - second.x) * (first.y - third.y));
    constexpr float MIN_FOOTPRINT = 1.0F;
    if (std::abs(denominator) < MIN_FOOTPRINT) {
        return;
    }

    // Lattice nodes inside the footprint's bounding box, clipped to the block of layers
    const Layer& center = layers[K_BLOCK_CENTER];
    const int blockWest = (center.cellX - 1) * K_CELLS;
    const int blockSouth = (center.cellY - 1) * K_CELLS;
    const int nodeWest
        = std::max(static_cast<int>(std::ceil(std::min({first.x, second.x, third.x}) / K_SPACING)), blockWest);
    const int nodeEast = std::min(static_cast<int>(std::floor(std::max({first.x, second.x, third.x}) / K_SPACING)),
                                  blockWest + (K_BLOCK * K_CELLS));
    const int nodeSouth
        = std::max(static_cast<int>(std::ceil(std::min({first.y, second.y, third.y}) / K_SPACING)), blockSouth);
    const int nodeNorth = std::min(static_cast<int>(std::floor(std::max({first.y, second.y, third.y}) / K_SPACING)),
                                   blockSouth + (K_BLOCK * K_CELLS));

    const float inverse = 1.0F / denominator;
    constexpr float EDGE_TOLERANCE = -1.0e-4F; // nodes exactly on a shared edge belong to both triangles
    for (int nodeY = nodeSouth; nodeY <= nodeNorth; ++nodeY) {
        const float worldY = static_cast<float>(nodeY) * K_SPACING;
        for (int nodeX = nodeWest; nodeX <= nodeEast; ++nodeX) {
            const float worldX = static_cast<float>(nodeX) * K_SPACING;
            const float weightFirst
                = (((second.y - third.y) * (worldX - third.x)) + ((third.x - second.x) * (worldY - third.y))) * inverse;
            const float weightSecond
                = (((third.y - first.y) * (worldX - third.x)) + ((first.x - third.x) * (worldY - third.y))) * inverse;
            const float weightThird = 1.0F - weightFirst - weightSecond;
            if (weightFirst < EDGE_TOLERANCE || weightSecond < EDGE_TOLERANCE || weightThird < EDGE_TOLERANCE) {
                continue;
            }
            const float height = (weightFirst * first.z) + (weightSecond * second.z) + (weightThird * third.z);

            // A node on a cell's west or south edge is also the last node of the cell before it
            const int cellX = floorDiv(nodeX, K_CELLS);
            const int cellY = floorDiv(nodeY, K_CELLS);
            const int localX = nodeX - (cellX * K_CELLS);
            const int localY = nodeY - (cellY * K_CELLS);
            for (int shareY = 0; shareY <= (localY == 0 ? 1 : 0); ++shareY) {
                for (int shareX = 0; shareX <= (localX == 0 ? 1 : 0); ++shareX) {
                    const int slotX = cellX - shareX - center.cellX + 1;
                    const int slotY = cellY - shareY - center.cellY + 1;
                    if (slotX < 0 || slotX >= K_BLOCK || slotY < 0 || slotY >= K_BLOCK) {
                        continue;
                    }
                    Layer& layer = layers.at(static_cast<std::size_t>((slotY * K_BLOCK) + slotX));
                    if (layer.top.empty()) {
                        layer.top.assign(static_cast<std::size_t>(K_NODES) * K_NODES, K_NOTHING);
                    }
                    float& top = layer.top[nodeIndex(shareX == 1 ? K_CELLS : localX, shareY == 1 ? K_CELLS : localY)];
                    top = std::max(top, height);
                }
            }
        }
    }
}

auto ShelterMap::Slope::of(const RE::NiPoint3& normal) -> Slope
{
    // Tilted past this a surface is a wall as far as snow is concerned (it holds none), and the
    // plane of one says nothing about the columns next to it
    constexpr float MIN_UP = 0.2F;
    if (normal.z < MIN_UP) {
        return {};
    }
    return {.dzdx = -normal.x / normal.z, .dzdy = -normal.y / normal.z};
}

auto ShelterMap::Slope::ofTriangle(const RE::NiPoint3& first,
                                   const RE::NiPoint3& second,
                                   const RE::NiPoint3& third) -> Slope
{
    const RE::NiPoint3 normal = (second - first).Cross(third - first);
    const float length = normal.Length();
    constexpr float MIN_LENGTH = 1.0e-6F; /**< Twice the area of a triangle that is no triangle */
    if (length <= MIN_LENGTH) {
        return {};
    }
    // Whichever way the triangle is wound, its slope is that of the side that faces up
    const RE::NiPoint3 unit = normal * (1.0F / length);
    return of(unit.z < 0.0F ? -unit : unit);
}

auto ShelterMap::Fade::of(float distance,
                          float edgeOpenness,
                          float edgeThrow) -> Fade
{
    // What the plain falloff is at the depth the edge is to lie at, raised to the power, is the
    // edge value. Kept off 0 and 1, where no power gets it there
    constexpr float MIN_EDGE = 0.01F;
    const float plain = 1.0F - (K_EDGE_DEPTH * K_EDGE_DEPTH * (3.0F - (2.0F * K_EDGE_DEPTH)));
    const float edge = std::clamp(edgeOpenness, MIN_EDGE, 1.0F - MIN_EDGE);
    return {.distance = distance, .power = std::log(edge) / std::log(plain), .edgeThrow = edgeThrow};
}

auto ShelterMap::Fade::even(float distance,
                            float gone,
                            float whole,
                            float edgeThrow) -> Fade
{
    constexpr float MIN_BAND = 0.01F;
    constexpr float HALF = 0.5F;
    Fade fade {
        .distance = distance, .isEven = true, .gone = std::clamp(gone, 0.0F, 1.0F - MIN_BAND), .edgeThrow = edgeThrow};
    fade.whole = std::max(whole, fade.gone + MIN_BAND);
    // Half gone is half way along the straight line, or sooner where the material does not show the
    // projection whole to begin with
    fade.edgeShare = 1.0F - (K_EVEN_SHARE * std::min(HALF / fade.shownInTheOpen(), 1.0F));
    return fade;
}

auto ShelterMap::Fade::shownInTheOpen() const -> float
{
    const float t = std::min((1.0F - gone) / (whole - gone), 1.0F);
    return t * t * (3.0F - (2.0F * t));
}

auto ShelterMap::Fade::distanceAt(const RE::NiPoint3& point) const -> float
{
    if (edgeThrow <= 0.0F) {
        return distance;
    }
    // Where the edge lies here. Swung out towards the drip line it eases off rather than reaching
    // it: from three quarters of its usual depth towards a quarter of it. The vertex fix puts its
    // outermost row about on the drip line, so an edge let out that far would be pinned half way
    // out to the next row, flat along the eave for as long as the wave lasted
    constexpr float KNEE = 0.75F;
    constexpr float FLOOR = 0.25F;
    constexpr float MIN_DISTANCE = 1.0F;
    const float usual = edgeShare * distance;
    return std::max(swungEdge(point, usual, edgeThrow, KNEE * usual, FLOOR * usual) / edgeShare, MIN_DISTANCE);
}

auto ShelterMap::swungEdge(const RE::NiPoint3& point,
                           float usual,
                           float edgeThrow,
                           float knee,
                           float limit) -> float
{
    // Below the knee the edge closes on the limit exponentially, with no kink, so the bend of a
    // wave that reaches that way is as round as the other
    const float edge = usual + (edgeThrow * swing(point.x, point.y));
    if (edge >= knee) {
        return edge;
    }
    const float range = knee - limit;
    return range > 0.0F ? limit + (range * std::exp((edge - knee) / range)) : limit;
}

auto ShelterMap::Fade::at(float depth) const -> float
{
    if (depth <= 0.0F) {
        return 1.0F;
    }
    if (depth >= distance) {
        return 0.0F;
    }
    const float t = depth / distance;
    if (isEven) {
        constexpr float WHOLE_SHARE = 1.0F - K_EVEN_SHARE;
        const float start = std::min(whole, 1.0F);
        if (t < WHOLE_SHARE) {
            return std::lerp(1.0F, start, t / WHOLE_SHARE); // nothing of this shows
        }
        // How much is to show, and the openness that shows that much: what shows is a smooth step
        // of the openness between gone and whole (the shader's blend), so this is one inverted
        const float shown = shownInTheOpen() * (1.0F - t) / K_EVEN_SHARE;
        constexpr float THIRD = 1.0F / 3.0F;
        const float step = 0.5F - std::sin(std::asin(std::clamp(1.0F - (2.0F * shown), -1.0F, 1.0F)) * THIRD);
        return std::min(gone + ((whole - gone) * step), start);
    }
    // A smooth step down over the distance, bent to the material
    return std::pow(1.0F - (t * t * (3.0F - (2.0F * t))), power);
}

auto ShelterMap::Field::mapOf(int cellX,
                              int cellY) const -> const Tops*
{
    const int slotX = cellX - centerX + 1;
    const int slotY = cellY - centerY + 1;
    if (slotX < 0 || slotX >= K_BLOCK || slotY < 0 || slotY >= K_BLOCK) {
        return nullptr;
    }
    return maps.at(static_cast<std::size_t>((slotY * K_BLOCK) + slotX)).get();
}

auto ShelterMap::Field::topAt(int nodeX,
                              int nodeY) const -> float
{
    const int cellX = floorDiv(nodeX, K_CELLS);
    const int cellY = floorDiv(nodeY, K_CELLS);
    const Tops* const map = mapOf(cellX, cellY);
    return map != nullptr ? map->nodes[nodeIndex(nodeX - (cellX * K_CELLS), nodeY - (cellY * K_CELLS))] : K_NOTHING;
}

auto ShelterMap::cellOf(float coordinate) -> int { return static_cast<int>(std::floor(coordinate / K_CELL_SIZE)); }

auto ShelterMap::nearestNodeOf(float coordinate) -> int
{
    return static_cast<int>(std::lround(coordinate / K_SPACING));
}

auto ShelterMap::Field::ceilingAt(const RE::NiPoint3& point,
                                  const Slope& slope,
                                  int nodeX,
                                  int nodeY) -> float
{
    return point.z + K_CLEARANCE + (slope.dzdx * ((static_cast<float>(nodeX) * K_SPACING) - point.x))
        + (slope.dzdy * ((static_cast<float>(nodeY) * K_SPACING) - point.y));
}

auto ShelterMap::Field::isCovered(const RE::NiPoint3& point,
                                  const Slope& slope) const -> bool
{
    const auto covered
        = [&](int nodeX, int nodeY) -> bool { return topAt(nodeX, nodeY) > ceilingAt(point, slope, nodeX, nodeY); };
    const int nodeX = nearestNodeOf(point.x);
    const int nodeY = nearestNodeOf(point.y);
    if (!covered(nodeX, nodeY)) {
        return false;
    }
    // ...and in one of the four blocks of four nodes that node is a corner of
    const auto sideCovered = [&](int blockY) -> bool {
        return covered(nodeX, blockY)
            && ((covered(nodeX - 1, nodeY) && covered(nodeX - 1, blockY))
                || (covered(nodeX + 1, nodeY) && covered(nodeX + 1, blockY)));
    };
    return sideCovered(nodeY - 1) || sideCovered(nodeY + 1);
}

auto ShelterMap::Field::nearestColumnSq(const RE::NiPoint3& point,
                                        const Slope& slope,
                                        bool covered,
                                        float reach) const -> float
{
    float nearestSq = reach * reach;
    const auto offsetSq = [](int node, float coordinate) -> float {
        const float delta = (static_cast<float>(node) * K_SPACING) - coordinate;
        return delta * delta;
    };
    const int nodeX = nearestNodeOf(point.x);
    const int nodeY = nearestNodeOf(point.y);

    const auto lookInto = [&](int groupX, int groupY) -> void {
        const int west = groupX * K_GROUP;
        const int south = groupY * K_GROUP;
        const int east = west + K_GROUP - 1;
        const int north = south + K_GROUP - 1;
        const float leastSq
            = offsetSq(std::clamp(nodeX, west, east), point.x) + offsetSq(std::clamp(nodeY, south, north), point.y);
        if (leastSq >= nearestSq) {
            return;
        }
        const int cellX = floorDiv(west, K_CELLS);
        const int cellY = floorDiv(south, K_CELLS);
        const Tops* const map = mapOf(cellX, cellY);
        if (map == nullptr) {
            nearestSq = covered ? nearestSq : leastSq; // nothing stands there
            return;
        }
        const int localX = west - (cellX * K_CELLS);
        const int localY = south - (cellY * K_CELLS);
        const Tops::Range& range = map->groups[(static_cast<std::size_t>(localY / K_GROUP) * K_GROUPS)
                                               + static_cast<std::size_t>(localX / K_GROUP)];
        // The point's surface is a plane, so over the group it is highest at one corner and
        // lowest at the one across
        const bool eastUp = slope.dzdx > 0.0F;
        const bool northUp = slope.dzdy > 0.0F;
        if (range.lowest > ceilingAt(point, slope, eastUp ? east : west, northUp ? north : south)) {
            nearestSq = covered ? leastSq : nearestSq; // every node of it is covered
            return;
        }
        if (range.highest <= ceilingAt(point, slope, eastUp ? west : east, northUp ? south : north)) {
            nearestSq = covered ? nearestSq : leastSq; // every node of it is open
            return;
        }

        // Some of each: row by row, the nearest to either side of the point
        std::array<float, K_GROUP> ceiling {}; // on the point's own row; ceilingAt's sum, taken apart
        for (int column = 0; column < K_GROUP; ++column) {
            ceiling[column]
                = point.z + K_CLEARANCE + (slope.dzdx * ((static_cast<float>(west + column) * K_SPACING) - point.x));
        }
        const int split = std::clamp(nodeX - west + 1, 0, K_GROUP); // columns up to the point's nearest
        for (int row = 0; row < K_GROUP; ++row) {
            const float rowSq = offsetSq(south + row, point.y);
            if (rowSq >= nearestSq) {
                continue;
            }
            const float rise = slope.dzdy * ((static_cast<float>(south + row) * K_SPACING) - point.y);
            const float* const tops = &map->nodes[nodeIndex(localX, localY + row)];
            std::uint32_t found = 0; // a bit per column that is what is looked for
            for (int column = 0; column < K_GROUP; ++column) {
                found |= static_cast<std::uint32_t>((tops[column] > ceiling[column] + rise) == covered) << column;
            }
            if (const std::uint32_t before = found & ((1U << split) - 1U); before != 0) {
                nearestSq = std::min(nearestSq, offsetSq(west + std::bit_width(before) - 1, point.x) + rowSq);
            }
            if (const std::uint32_t after = found >> split; after != 0) {
                nearestSq = std::min(nearestSq, offsetSq(west + split + std::countr_zero(after), point.x) + rowSq);
            }
        }
    };

    // Group by group, in rings out from the point's own, for as long as a ring can have anything
    // nearer: the point is within half a spacing of its nearest node, so every node of a ring
    // lies farther off than the groups between are wide, less that
    const int ownX = floorDiv(nodeX, K_GROUP);
    const int ownY = floorDiv(nodeY, K_GROUP);
    constexpr float HALF = 0.5F;
    lookInto(ownX, ownY);
    for (int ring = 1;; ++ring) {
        const float least = ((static_cast<float>(ring - 1) * static_cast<float>(K_GROUP)) + HALF) * K_SPACING;
        if (least * least >= nearestSq) {
            break;
        }
        forEachOnRing(ownX, ownY, ring, lookInto);
    }
    return nearestSq;
}

auto ShelterMap::Field::depthUnderCover(const RE::NiPoint3& point,
                                        const Slope& slope,
                                        float reach) const -> float
{
    // Distance to the nearest column that is open at this height - the drip line, from inside
    constexpr float HALF_SPACING = K_SPACING * 0.5F;
    const float nearestSq = nearestColumnSq(point, slope, false, reach);
    // The drip line runs somewhere between that open column and the covered one before it; half a
    // spacing is the unbiased guess (measuring to the node itself reads 0 to K_SPACING too deep)
    return std::max(std::sqrt(nearestSq) - HALF_SPACING, 0.0F);
}

auto ShelterMap::Field::distanceToCover(const RE::NiPoint3& point,
                                        const Slope& slope,
                                        float reach) const -> float
{
    // Looked for half a spacing past where it stops mattering, so that a column just that far off
    // and none at all both come out as more than reach
    constexpr float HALF_SPACING = K_SPACING * 0.5F;
    return std::max(std::sqrt(nearestColumnSq(point, slope, true, reach + K_SPACING)) - HALF_SPACING, 0.0F);
}

auto ShelterMap::Field::opennessAt(const RE::NiPoint3& point,
                                   const Slope& slope,
                                   const Fade& fade) const -> float
{
    if (!isCovered(point, slope)) {
        return 1.0F; // most points; the swing and the search are for the others
    }
    // The fade as it is here (swung), plus the spacing depthUnderCover's estimate gives up: a
    // point deep under cover has to be able to reach 0, or nothing ever counts as covered
    Fade here = fade;
    here.distance = fade.distanceAt(point);
    return here.at(depthUnderCover(point, slope, here.distance + K_SPACING));
}

auto ShelterMap::Field::heightAt(float x,
                                 float y) const -> float
{
    return topAt(nearestNodeOf(x), nearestNodeOf(y));
}

auto ShelterMap::Field::anyCoverOver(float minX,
                                     float minY,
                                     float maxX,
                                     float maxY,
                                     float lowZ) const -> bool
{
    // The nodes whose columns pass over the rectangle, clipped to what the field knows about
    const int fieldWest = (centerX - 1) * K_CELLS;
    const int fieldSouth = (centerY - 1) * K_CELLS;
    const int nodeWest = std::max(static_cast<int>(std::floor(minX / K_SPACING)), fieldWest);
    const int nodeEast = std::min(static_cast<int>(std::ceil(maxX / K_SPACING)), fieldWest + (K_BLOCK * K_CELLS));
    const int nodeSouth = std::max(static_cast<int>(std::floor(minY / K_SPACING)), fieldSouth);
    const int nodeNorth = std::min(static_cast<int>(std::ceil(maxY / K_SPACING)), fieldSouth + (K_BLOCK * K_CELLS));
    const float coveredAbove = lowZ + K_CLEARANCE;
    for (int nodeY = nodeSouth; nodeY <= nodeNorth; ++nodeY) {
        for (int nodeX = nodeWest; nodeX <= nodeEast; ++nodeX) {
            if (topAt(nodeX, nodeY) > coveredAbove) {
                return true;
            }
        }
    }
    return false;
}

auto ShelterMap::Field::initialOpenness(std::span<const RE::NiPoint3> positions,
                                        std::span<const RE::NiPoint3> normals,
                                        const Fade& fade,
                                        std::vector<float>& openness) const -> bool
{
    openness.assign(positions.size(), 1.0F);
    bool anyCover = false;
    for (std::size_t index = 0; index < positions.size(); ++index) {
        openness[index]
            = opennessAt(positions[index], index < normals.size() ? Slope::of(normals[index]) : Slope {}, fade);
        anyCover = anyCover || openness[index] < 1.0F;
    }
    return anyCover;
}

void ShelterMap::Field::settleOpenness(std::span<const RE::NiPoint3> positions,
                                       std::span<const std::uint16_t> indices,
                                       const Fade& fade,
                                       float edgeOpenness,
                                       const std::vector<bool>& measured,
                                       std::vector<float>& openness) const
{
    if (indices.empty() || openness.size() != positions.size()) {
        return;
    }
    const auto opennessAt
        = [&](const RE::NiPoint3& point, const Slope& slope) -> float { return this->opennessAt(point, slope, fade); };

    // Which vertices are in the open is decided now: those are never lowered, and they are the ends
    // the third step measures from
    std::vector<bool> isOpen(positions.size());
    for (std::size_t index = 0; index < positions.size(); ++index) {
        isOpen[index] = openness[index] >= 1.0F;
    }
    // ...and which stand as they are: the ones ShelterRefinement measured. Every step below reads
    // them and none writes them
    const auto stands = [&](std::size_t vertex) -> bool { return vertex < measured.size() && measured[vertex]; };
    const auto movable = [&](std::size_t vertex) -> bool { return !isOpen[vertex] && !stands(vertex); };
    const auto isTriangle = [&](const std::array<std::size_t, 3>& triangle) -> bool {
        return triangle[0] < positions.size() && triangle[1] < positions.size() && triangle[2] < positions.size();
    };

    // Second step: the inside of every triangle that has a covered corner. Where the corners
    // interpolate to more openness than a probe in the middle has, the covered corners are lowered
    // just enough to close the gap, the excess spread over them in proportion to their weight at
    // the probe; a corner ends at the lowest value any probe asks of it. Open corners are never
    // touched: a triangle that is mostly in the open keeps its snow there. Neither are measured
    // ones, and a triangle with no other kind is not looked at.
    constexpr std::array<std::array<float, 3>, 4> PROBES {
        {{1.0F / 3.0F, 1.0F / 3.0F, 1.0F / 3.0F}, {0.5F, 0.5F, 0.0F}, {0.0F, 0.5F, 0.5F}, {0.5F, 0.0F, 0.5F}}};
    std::vector<float> lowered(openness);
    for (std::size_t corner = 0; corner + 2 < indices.size(); corner += 3) {
        const std::array<std::size_t, 3> triangle {indices[corner], indices[corner + 1], indices[corner + 2]};
        if (!isTriangle(triangle) || std::ranges::none_of(triangle, movable)) {
            continue;
        }
        const RE::NiPoint3& first = positions[triangle[0]];
        const RE::NiPoint3& second = positions[triangle[1]];
        const RE::NiPoint3& third = positions[triangle[2]];
        const Slope slope = Slope::ofTriangle(first, second, third);
        for (const auto& weights : PROBES) {
            float interpolated = 0.0F;
            float coveredWeight = 0.0F;
            for (std::size_t k = 0; k < triangle.size(); ++k) {
                const std::size_t vertex = triangle.at(k);
                interpolated += weights.at(k) * openness[vertex];
                coveredWeight += movable(vertex) ? weights.at(k) : 0.0F;
            }
            if (interpolated <= 0.0F || coveredWeight <= 0.0F) {
                continue; // nothing left to lower, or nothing here that may be
            }
            const RE::NiPoint3 probe = (first * weights[0]) + (second * weights[1]) + (third * weights[2]);
            const float excess = interpolated - opennessAt(probe, slope);
            if (excess <= 0.0F) {
                continue;
            }
            const float cut = excess / coveredWeight;
            for (const std::size_t vertex : triangle) {
                if (movable(vertex)) {
                    lowered[vertex] = std::min(lowered[vertex], std::max(openness[vertex] - cut, 0.0F));
                }
            }
        }
    }
    openness.swap(lowered);

    // Third step: put the snow edge where cover begins on every edge that crosses a drip line
    constexpr float MIN_EDGE_LENGTH = 1.0F; /**< Shorter is a doubled vertex, not a direction */
    const auto edgeLength
        = [&](std::size_t from, std::size_t to) -> float { return (positions[to] - positions[from]).Length(); };
    // Fraction of an edge, measured from its first vertex, that lies in the open
    const auto inTheOpen = [&](std::size_t from, std::size_t to, const Slope& slope) -> float {
        const RE::NiPoint3& start = positions[from];
        const RE::NiPoint3 delta = positions[to] - start;
        for (int sample = 1; sample <= K_EDGE_SAMPLES; ++sample) {
            const float fraction = static_cast<float>(sample) / static_cast<float>(K_EDGE_SAMPLES);
            if (isCovered(start + (delta * fraction), slope)) {
                return (static_cast<float>(sample) - 0.5F) / static_cast<float>(K_EDGE_SAMPLES);
            }
        }
        return 1.0F;
    };

    /**
     * An edge whose covered end, even at 0, leaves the crossing beyond its target
     */
    struct Overrun {
        std::size_t open;
        std::size_t covered;
        float target;
    };
    std::vector<Overrun> overruns;
    const auto localize = [&](std::size_t covered, std::size_t open, const Slope& slope) -> void {
        const float length = edgeLength(open, covered);
        if (length <= MIN_EDGE_LENGTH) {
            return;
        }
        // Interpolated openness runs from 1 at the open end to the covered vertex's value; it has
        // to pass edgeOpenness at the target fraction, which fixes that value. The edge lies
        // edgeShare of the fade in from where cover begins, the fade as it is at that spot
        constexpr float MIN_TARGET = 0.05F;
        const float openShare = inTheOpen(open, covered, slope);
        const RE::NiPoint3 dripLine = positions[open] + ((positions[covered] - positions[open]) * openShare);
        const float target
            = std::clamp(openShare + (fade.edgeShare * fade.distanceAt(dripLine) / length), MIN_TARGET, 1.0F);
        const float needed = 1.0F - ((1.0F - edgeOpenness) / target);
        if (!stands(covered)) {
            openness[covered] = std::max(openness[covered], std::clamp(needed, 0.0F, 1.0F));
        }
        if (needed < 0.0F) {
            overruns.push_back({.open = open, .covered = covered, .target = target});
        }
    };

    for (std::size_t corner = 0; corner + 2 < indices.size(); corner += 3) {
        const std::array<std::size_t, 3> triangle {indices[corner], indices[corner + 1], indices[corner + 2]};
        if (!isTriangle(triangle)) {
            continue;
        }
        const Slope slope = Slope::ofTriangle(positions[triangle[0]], positions[triangle[1]], positions[triangle[2]]);
        for (const std::size_t covered : triangle) {
            for (const std::size_t open : triangle) {
                // ...unless both ends are measured: there is nothing on that edge to move
                if (!isOpen[covered] && isOpen[open] && !(stands(covered) && stands(open))) {
                    localize(covered, open, slope);
                }
            }
        }
    }
    if (overruns.empty()) {
        return;
    }

    // Fourth step: an edge the third could not settle has one value left to move, the open end's.
    // It is lowered so that the interpolation passes edgeOpenness at the target after all - but
    // only where the open vertex stands on the drip line: along every edge from it the open
    // surface stays within dripLineReach of cover, so what it thins is confined to a strip that
    // wide along the eave. A vertex with an edge running away from cover is anchored in the open
    // and keeps its snow, whatever a long edge under a roof asks of it; an edge running along an
    // eave anchors nothing, its whole length being close to cover. An edge whose covered end is
    // itself above edgeOpenness is snowy to that end and beyond the open end's reach. The strip
    // stops growing with the fade where thinning any farther out would show as snow missing in the
    // open: a wide fade is for what lies under the roof
    constexpr float MAX_DRIP_LINE_REACH = 64.0F;
    const float dripLineReach = std::clamp(0.5F * fade.distance, K_SPACING, MAX_DRIP_LINE_REACH);
    std::vector<float> wanted(positions.size(), 1.0F); // the lowest value any overrun asks of an open vertex
    for (const auto& overrun : overruns) {
        const float coveredEnd = openness[overrun.covered];
        if (coveredEnd >= edgeOpenness || stands(overrun.open)) {
            continue;
        }
        const float value = (edgeOpenness - (coveredEnd * overrun.target)) / (1.0F - overrun.target);
        wanted[overrun.open] = std::min(wanted[overrun.open], std::clamp(value, 0.0F, 1.0F));
    }
    // Whether the open run of an edge, walked from its first vertex, gets farther than
    // dripLineReach from any cover
    const auto runsAwayFromCover = [&](std::size_t from, std::size_t to, const Slope& slope) -> bool {
        const RE::NiPoint3& start = positions[from];
        const RE::NiPoint3 delta = positions[to] - start;
        for (int sample = 0; sample <= K_EDGE_SAMPLES; ++sample) {
            const RE::NiPoint3 point
                = start + (delta * (static_cast<float>(sample) / static_cast<float>(K_EDGE_SAMPLES)));
            if (isCovered(point, slope)) {
                return false; // the rest of the edge lies under cover
            }
            if (distanceToCover(point, slope, dripLineReach) > dripLineReach) {
                return true;
            }
        }
        return false;
    };
    std::vector<bool> anchored(positions.size());
    for (std::size_t corner = 0; corner + 2 < indices.size(); corner += 3) {
        const std::array<std::size_t, 3> triangle {indices[corner], indices[corner + 1], indices[corner + 2]};
        if (!isTriangle(triangle)
            || (wanted[triangle[0]] >= 1.0F && wanted[triangle[1]] >= 1.0F && wanted[triangle[2]] >= 1.0F)) {
            continue;
        }
        const Slope slope = Slope::ofTriangle(positions[triangle[0]], positions[triangle[1]], positions[triangle[2]]);
        for (const std::size_t vertex : triangle) {
            if (wanted[vertex] >= 1.0F || anchored[vertex]) {
                continue;
            }
            for (const std::size_t other : triangle) {
                if (other != vertex && edgeLength(vertex, other) > MIN_EDGE_LENGTH
                    && runsAwayFromCover(vertex, other, slope)) {
                    anchored[vertex] = true;
                    break;
                }
            }
        }
    }
    for (std::size_t index = 0; index < positions.size(); ++index) {
        if (wanted[index] < 1.0F && !anchored[index]) {
            openness[index] = std::min(openness[index], wanted[index]);
        }
    }
}

auto ShelterMap::tally(std::span<const float> openness,
                       std::span<const float> facing,
                       float holdsSnowFrom,
                       float edgeOpenness) -> Tally
{
    Tally counts;
    for (std::size_t index = 0; index < openness.size() && index < facing.size(); ++index) {
        if (facing[index] < holdsSnowFrom) {
            continue;
        }
        ++counts.holders;
        counts.covered += openness[index] < 1.0F ? 1 : 0;
        counts.buried += openness[index] <= 0.0F ? 1 : 0;
        counts.bare += openness[index] < edgeOpenness ? 1 : 0;
    }
    return counts;
}

auto ShelterMap::judge(const Tally& counts,
                       bool maskable) -> Verdict
{
    if (counts.holders == 0) {
        return Verdict::OPEN; // nothing on it shows snow either way
    }
    if (!maskable) {
        return counts.bare * 2 >= counts.holders ? Verdict::SHELTERED : Verdict::OPEN;
    }
    if (counts.covered == 0) {
        return Verdict::OPEN;
    }
    return counts.buried == counts.holders ? Verdict::SHELTERED : Verdict::PARTIAL;
}

auto ShelterMap::combine(const std::vector<std::shared_ptr<const Heights>>& layers) -> std::shared_ptr<const Tops>
{
    Heights combined;
    for (const auto& layer : layers) {
        if (layer == nullptr || layer->empty()) {
            continue;
        }
        if (combined.empty()) {
            combined = *layer;
            continue;
        }
        std::ranges::transform(
            combined, *layer, combined.begin(), [](float lhs, float rhs) -> float { return std::max(lhs, rhs); });
    }
    return combined.empty() ? nullptr : std::make_shared<const Tops>(std::move(combined));
}
