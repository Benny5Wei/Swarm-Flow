#pragma once
#include <cmath>

// Ground/support selection is a position constraint, not a semantic object ID.
// FastGeo may re-index a pooled collision instance when streaming changes. Only
// an actually retraced, same-component, same-position horizontal support may be
// refreshed. Landmark identity always remains strict.
inline bool SelectionReferencePass(bool TraceValid, bool ComponentMatches,
    bool ItemMatches, double PositionError, bool Support, bool FastGeo,
    double OldNormalZ, double NewNormalZ, double NormalError, bool Horizontal = true)
{
    if (!TraceValid || !ComponentMatches || !std::isfinite(PositionError) || PositionError > .05)
        return false;
    if (Support && (!std::isfinite(OldNormalZ) || !std::isfinite(NewNormalZ) ||
        !std::isfinite(NormalError) || (Horizontal && (OldNormalZ > -.9 || NewNormalZ > -.9)) || NormalError > .01))
        return false;
    return ItemMatches || (Support && FastGeo);
}
