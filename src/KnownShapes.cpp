#include "KnownShapes.hpp"

#include "PCH.h"

#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

using namespace XPMF;

auto KnownShapes::drawsOwn(RE::BSTriShape& shape,
                           const RE::BSGraphics::TriShape* source) -> bool
{
    const std::scoped_lock lock(s_lock);
    if (const auto found = s_shapes.find(&shape); found != s_shapes.end()) {
        return found->second.source == source;
    }
    if (shape.GetRefCount() > 0) {
        s_shapes.emplace(&shape, Entry {.shape = RE::NiPointer<RE::BSTriShape> {&shape}, .source = source});
    }
    return true;
}

auto KnownShapes::sweep() -> std::vector<RE::NiPointer<RE::BSTriShape>>
{
    // Let go by the caller, after the lock: a shape's destructor is the engine's, and a loader
    // thread may be waiting to put a clone on record
    std::vector<RE::NiPointer<RE::BSTriShape>> gone;
    const std::scoped_lock lock(s_lock);
    for (std::size_t count = 0; count < K_SWEEP_BUCKETS && gone.size() < K_SWEEP_SHAPES; ++count) {
        if (s_nextBucket >= s_shapes.bucket_count()) {
            s_nextBucket = 0; // round again, or the table was rebuilt smaller
        }
        // Collected first, then erased: erasing moves on what the bucket's iterators stand on
        const std::size_t first = gone.size();
        for (auto item = s_shapes.begin(s_nextBucket); item != s_shapes.end(s_nextBucket); ++item) {
            // Nothing can take a new reference on a shape only this record holds: whoever would
            // has to come by it through somebody who holds it
            if (item->second.shape->GetRefCount() <= 1) {
                gone.push_back(std::move(item->second.shape));
            }
        }
        for (std::size_t index = first; index < gone.size(); ++index) {
            s_shapes.erase(gone[index].get());
        }
        ++s_nextBucket;
    }
    return gone;
}
