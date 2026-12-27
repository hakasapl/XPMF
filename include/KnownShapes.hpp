#pragma once

#include "PCH.h"

#include <cstddef>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace XPMF {

/**
 * @brief Remembers the renderer data each shape came with, to tell when it draws somebody else's
 *
 * A shape's renderer data is not this plugin's alone to swap: the foliage mods have a plant draw
 * data of their own while it is bent, and put the model's back when it is at rest. Such data must
 * not be taken for the model's. How long it lives is its owner's affair - Interactive Foliage
 * keeps it inside an object of its own and destroys that on a timer, whoever holds a reference -
 * it may be part of the mesh only, and its owner puts the model's back only where it finds its
 * own. Nothing on the data says whose it is, so it is told by the shape: a static's data is what
 * it was cloned with, for good, and anything else on it that is not a variant of that is
 * another's.
 *
 * What a shape is first seen with counts as its own: at Clone3D for statics, before anything has
 * bent them, at a cell's first gather for the rest.
 *
 * Every shape on record is held by a reference, so that its address stays its own; sweep() lets
 * go of those nothing else holds any more.
 */
class KnownShapes {
public:
    KnownShapes() = delete;

    /**
     * @brief Whether a shape draws the data it came with; one not seen before is put on record
     *
     * Thread safe; called from the loader threads (Clone3D) and the main thread.
     *
     * @param shape The shape. One nothing holds yet (a clone's root before the engine takes it) is
     *        answered for but not recorded: the record's reference would be its only one
     * @param source What it draws, resolved to the model's (ProjectedVertexData::sourceOf);
     *        compared, never dereferenced
     */
    [[nodiscard]] static auto drawsOwn(RE::BSTriShape& shape,
                                       const RE::BSGraphics::TriShape* source) -> bool;

    /**
     * @brief Takes some of the shapes only this record still holds off it; main thread
     *
     * A part of the record at a time, going on where the last call left off.
     *
     * @return The shapes taken off, whose last references go with the vector
     */
    [[nodiscard]] static auto sweep() -> std::vector<RE::NiPointer<RE::BSTriShape>>;

private:
    constexpr static std::size_t K_SWEEP_BUCKETS = 512; /**< Hash buckets, of about a shape each, looked through
                                                           per sweep */
    constexpr static std::size_t K_SWEEP_SHAPES = 256; /**< Shapes let go per sweep at most, give or take a bucket */

    struct Entry {
        RE::NiPointer<RE::BSTriShape> shape;
        const RE::BSGraphics::TriShape* source {};
    };

    static inline std::mutex s_lock; /**< Guards everything below */
    static inline std::unordered_map<const RE::BSTriShape*, Entry> s_shapes;
    static inline std::size_t s_nextBucket = 0; /**< Where the next sweep starts */
};

} // namespace XPMF
