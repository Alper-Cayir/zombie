// This file defines an interface for performing geometric queries on a domain boundary,
// such as computing distances to the boundary, projecting points to the boundary, and
// intersecting rays with the boundary. As part of the problem setup, users of Zombie
// should populate the callback functions defined by the GeometricQueries interface for
// the boundary representation used in their application.
//
// For surface meshes in 2D and 3D, the FcpwBoundaryHandler class provides a
// convenient way to populate the GeometricQueries interface; refer to the
// 'populateGeometricQueriesForBoundary' functions in fcpw_geometric_queries.h for details.

#pragma once

#include <cstring>
#include <functional>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>

#define ZOMBIE_RAY_OFFSET 1e-6f

namespace zombie {

template <size_t DIM>
using Vector = Eigen::Matrix<float, DIM, 1>;
using Vector2 = Vector<2>;
using Vector3 = Vector<3>;

template <size_t DIM>
struct IntersectionPoint {
    // constructors
    IntersectionPoint(): pt(Vector<DIM>::Zero()),
                         normal(Vector<DIM>::Zero()),
                         dist(std::numeric_limits<float>::max()) {}
    IntersectionPoint(const Vector<DIM>& pt_, const Vector<DIM>& normal_, float dist_):
                      pt(pt_), normal(normal_), dist(dist_) {}

    // members
    Vector<DIM> pt;
    Vector<DIM> normal;
    float dist;
};

template <size_t DIM>
struct BoundarySample {
    // constructors
    BoundarySample(): pt(Vector<DIM>::Zero()),
                      normal(Vector<DIM>::Zero()),
                      pdf(0.0f) {}
    BoundarySample(const Vector<DIM>& pt_, const Vector<DIM>& normal_, float pdf_):
                   pt(pt_), normal(normal_), pdf(pdf_) {}

    // members
    Vector<DIM> pt;
    Vector<DIM> normal;
    float pdf;
};

template <size_t DIM>
struct GeometricQueries {
    // constructors
    GeometricQueries();
    GeometricQueries(bool domainIsWatertight_,
                     const Vector<DIM>& domainMin_,
                     const Vector<DIM>& domainMax_);

    // members
    bool hasNonEmptyAbsorbingBoundary;
    bool hasNonEmptyReflectingBoundary;
    bool domainIsWatertight;
    Vector<DIM> domainMin, domainMax;

    // when true, closest-hit ray queries and line-of-sight tests against the boundary call the
    // geometry backend's robust ray query instead of its default one; with the FCPW backend that
    // is, for triangles (3D), the watertight test of Woop, Benthin and Wald (Watertight
    // Ray/Triangle Intersection, JCGT 2013) with conservative BVH traversal: a ray aimed at an
    // edge shared by two triangles hits one of them, and only exactly parallel rays are skipped,
    // where the default test also skips rays at a small fixed angle-and-area threshold; ray
    // directions are passed with -0 components replaced by +0, which the robust set-up needs;
    // for line segments (2D) the backend's robust test is its default test; false (the default)
    // keeps the original queries; the flag is read at query time
    bool robustRayQueries;

    // computes the distance to the boundary
    std::function<float(const Vector<DIM>&, bool)> computeDistToAbsorbingBoundary;
    std::function<float(const Vector<DIM>&, bool)> computeDistToReflectingBoundary;
    std::function<float(const Vector<DIM>&, bool)> computeDistToBoundary; // set automatically

    // projects a point to the boundary
    std::function<bool(Vector<DIM>&, Vector<DIM>&, float&, bool)> projectToAbsorbingBoundary;
    std::function<bool(Vector<DIM>&, Vector<DIM>&, float&, bool)> projectToReflectingBoundary;
    std::function<bool(Vector<DIM>&, Vector<DIM>&, float&, bool)> projectToBoundary; // set automatically

    // offsets a point along a direction: used where a walk departs from the boundary (the walk
    // point and the origin of its ray query); the direction is the unit inward normal
    std::function<Vector<DIM>(const Vector<DIM>&, const Vector<DIM>&)> offsetPointAlongDirection; // set automatically

    // offsets a point along a direction for the line-of-sight test (both end points)
    std::function<Vector<DIM>(const Vector<DIM>&, const Vector<DIM>&)> offsetPointForVisibility; // set automatically

    // offset lengths: a negative value (the default) keeps the default rule of
    // offsetPointAlongDirectionImpl (a fixed length near the origin and a fixed number of float
    // steps per coordinate further out); a value >= 0 moves the point by exactly that distance
    // along the given direction; departureOffset drives offsetPointAlongDirection and
    // visibilityOffset drives offsetPointForVisibility; both are read at query time
    float departureOffset;
    float visibilityOffset;

    // when true, and only for an offset >= 0, a point offset from the reflecting boundary is
    // checked against the nearest reflecting boundary face within the offset length: if it lies
    // less than that depth on the inner side of the face's plane (by more than two float steps at
    // the point's largest coordinate, which absorbs rounding) or on its outer side, it is
    // moved along the face's inward normal (opposite to the face normal, the same convention as
    // the offset direction -normal used by the walks) to that depth, up to 3 times (one face per
    // pass, for points near edges and corners where a step along one face's normal leaves the
    // point on or across a neighbouring face); the line-of-sight test applies the same check, with the
    // visibility offset as depth, to an end point that is not offset (a walk point that is not
    // flagged as on the boundary but lies on or near it); the face normal decides the side, which
    // is exact when the nearest point lies inside a face, and also at edges and vertices where
    // the faces meet at 90 degrees or more on the inner side; it assumes a single-sided problem
    // whose face normals point out of the domain (normal flips for solveDoubleSided are not taken
    // into account); offsetPointAlongDirection is also used for ray origins on the absorbing
    // boundary and by the reverse walk, where the check likewise uses the reflecting faces; false
    // (the default) keeps the original behaviour; read at query time
    bool containOffsetPoints;

    // moves a point to at least the given depth inside the reflecting boundary as described for
    // containOffsetPoints; returns the point unchanged when no geometry backend provides it
    std::function<Vector<DIM>(const Vector<DIM>&, float)> pushInsideReflectingBoundary;

    // intersects a ray with the boundary
    std::function<bool(const Vector<DIM>&, const Vector<DIM>&, const Vector<DIM>&,
                       float, bool, IntersectionPoint<DIM>&)> intersectAbsorbingBoundary;
    std::function<bool(const Vector<DIM>&, const Vector<DIM>&, const Vector<DIM>&,
                       float, bool, IntersectionPoint<DIM>&)> intersectReflectingBoundary;
    std::function<bool(const Vector<DIM>&, const Vector<DIM>&, const Vector<DIM>&,
                       float, bool, bool, IntersectionPoint<DIM>&)> intersectBoundary; // set automatically
    std::function<int(const Vector<DIM>&, const Vector<DIM>&, const Vector<DIM>&,
                      float, bool, std::vector<IntersectionPoint<DIM>>&)> intersectAbsorbingBoundaryAllHits;
    std::function<int(const Vector<DIM>&, const Vector<DIM>&, const Vector<DIM>&,
                      float, bool, std::vector<IntersectionPoint<DIM>>&)> intersectReflectingBoundaryAllHits;
    std::function<int(const Vector<DIM>&, const Vector<DIM>&, const Vector<DIM>&,
                      float, bool, bool, std::vector<IntersectionPoint<DIM>>&)> intersectBoundaryAllHits; // set automatically

    // checks whether there is a line of sight between two points
    std::function<bool(const Vector<DIM>&, const Vector<DIM>&, const Vector<DIM>&,
                       const Vector<DIM>&, bool, bool)> intersectsWithReflectingBoundary;

    // samples a point on the reflecting boundary
    std::function<bool(const Vector<DIM>&, float, const Vector<DIM>&, BoundarySample<DIM>&)> sampleReflectingBoundary;

    // samples a point on the reflecting boundary from an equal mixture of uniform-area
    // sampling and sampling with density proportional to 1/r around the query point
    // (optional; empty unless provided by the geometry backend); the three floats are
    // the extra random numbers for the distance, the angle and the choice of method
    std::function<bool(const Vector<DIM>&, float, const Vector<DIM>&, float, float, float,
                       BoundarySample<DIM>&)> sampleReflectingBoundaryPolar;

    // computes the radius of a star-shaped region on the reflecting boundary
    std::function<float(const Vector<DIM>&, float, float, float, bool)> computeStarRadiusForReflectingBoundary;

    // checks if a point is inside the domain (assuming it is watertight)
    std::function<bool(const Vector<DIM>&)> insideDomain; // set automatically

    // checks if a point is inside or outside the bounding domain
    std::function<bool(const Vector<DIM>&)> insideBoundingDomain; // set automatically
    std::function<bool(const Vector<DIM>&)> outsideBoundingDomain; // set automatically

    // computes the signed volume of the domain
    std::function<float()> computeAbsorbingBoundarySignedVolume;
    std::function<float()> computeReflectingBoundarySignedVolume;
    std::function<float()> computeDomainSignedVolume; // set automatically

protected:
    // default implementation for populating queries
    void populate();
};

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Implementation

template <size_t DIM>
GeometricQueries<DIM>::GeometricQueries():
hasNonEmptyAbsorbingBoundary(false),
hasNonEmptyReflectingBoundary(false),
domainIsWatertight(true),
domainMin(Vector<DIM>::Constant(std::numeric_limits<float>::lowest())),
domainMax(Vector<DIM>::Constant(std::numeric_limits<float>::max())),
robustRayQueries(false),
departureOffset(-1.0f),
visibilityOffset(-1.0f),
containOffsetPoints(false)
{
    populate();
}

template <size_t DIM>
GeometricQueries<DIM>::GeometricQueries(bool domainIsWatertight_,
                                        const Vector<DIM>& domainMin_,
                                        const Vector<DIM>& domainMax_):
hasNonEmptyAbsorbingBoundary(false),
hasNonEmptyReflectingBoundary(false),
domainIsWatertight(domainIsWatertight_),
domainMin(domainMin_),
domainMax(domainMax_),
robustRayQueries(false),
departureOffset(-1.0f),
visibilityOffset(-1.0f),
containOffsetPoints(false)
{
    populate();
}

template <size_t DIM>
Vector<DIM> offsetPointAlongDirectionImpl(const Vector<DIM>& p, const Vector<DIM>& n)
{
    return p + ZOMBIE_RAY_OFFSET*n;
}

inline float intAsFloat(int a)
{
    float b;
    std::memcpy(&b, &a, sizeof(float));

    return b;
}

inline int floatAsInt(float a)
{
    int b;
    std::memcpy(&b, &a, sizeof(int));

    return b;
}

template <>
inline Vector2 offsetPointAlongDirectionImpl<2>(const Vector2& p, const Vector2& n)
{
    // source: https://link.springer.com/content/pdf/10.1007%2F978-1-4842-4427-2_6.pdf
    const float origin = 1.0f/32.0f;
    const float floatScale = 1.0f/65536.0f;
    const float intScale = 256.0f;

    Eigen::Vector2i nOffset(n(0)*intScale, n(1)*intScale);
    Eigen::Vector2f pOffset(intAsFloat(floatAsInt(p(0)) + (p(0) < 0 ? -nOffset(0) : nOffset(0))),
                            intAsFloat(floatAsInt(p(1)) + (p(1) < 0 ? -nOffset(1) : nOffset(1))));

    return Vector2(std::fabs(p(0)) < origin ? p(0) + floatScale*n(0) : pOffset(0),
                   std::fabs(p(1)) < origin ? p(1) + floatScale*n(1) : pOffset(1));
}

template <>
inline Vector3 offsetPointAlongDirectionImpl<3>(const Vector3& p, const Vector3& n)
{
    // source: https://link.springer.com/content/pdf/10.1007%2F978-1-4842-4427-2_6.pdf
    const float origin = 1.0f/32.0f;
    const float floatScale = 1.0f/65536.0f;
    const float intScale = 256.0f;

    Eigen::Vector3i nOffset(n(0)*intScale, n(1)*intScale, n(2)*intScale);
    Eigen::Vector3f pOffset(intAsFloat(floatAsInt(p(0)) + (p(0) < 0 ? -nOffset(0) : nOffset(0))),
                            intAsFloat(floatAsInt(p(1)) + (p(1) < 0 ? -nOffset(1) : nOffset(1))),
                            intAsFloat(floatAsInt(p(2)) + (p(2) < 0 ? -nOffset(2) : nOffset(2))));

    return Vector3(std::fabs(p(0)) < origin ? p(0) + floatScale*n(0) : pOffset(0),
                   std::fabs(p(1)) < origin ? p(1) + floatScale*n(1) : pOffset(1),
                   std::fabs(p(2)) < origin ? p(2) + floatScale*n(2) : pOffset(2));
}

template <size_t DIM>
void GeometricQueries<DIM>::populate()
{
    computeDistToAbsorbingBoundary = [this](const Vector<DIM>& x, bool computeSignedDistance) -> float {
        Vector<DIM> u = this->domainMin - x;
        Vector<DIM> v = x - this->domainMax;

        return u.cwiseMin(v).norm();
    };
    computeDistToReflectingBoundary = [](const Vector<DIM>& x, bool computeSignedDistance) -> float {
        return std::numeric_limits<float>::max();
    };
    computeDistToBoundary = [this](const Vector<DIM>& x, bool computeSignedDistance) -> float {
        float d1 = this->computeDistToAbsorbingBoundary(x, computeSignedDistance);
        float d2 = this->computeDistToReflectingBoundary(x, computeSignedDistance);

        return std::fabs(d1) < std::fabs(d2) ? d1 : d2;
    };
    projectToAbsorbingBoundary = [](Vector<DIM>& x, Vector<DIM>& normal,
                                    float& distance, bool computeSignedDistance) -> bool {
        distance = 0.0f;
        return false;
    };
    projectToReflectingBoundary = [](Vector<DIM>& x, Vector<DIM>& normal,
                                     float& distance, bool computeSignedDistance) -> bool {
        distance = 0.0f;
        return false;
    };
    projectToBoundary = [this](Vector<DIM>& x, Vector<DIM>& normal,
                               float& distance, bool computeSignedDistance) -> bool {
        distance = std::numeric_limits<float>::max();
        bool didProject = false;
        Vector<DIM> absorbingBoundaryPt = x;
        Vector<DIM> reflectingBoundaryPt = x;
        Vector<DIM> absorbingBoundaryNormal;
        Vector<DIM> reflectingBoundaryNormal;
        float distanceToAbsorbingBoundary;
        float distanceToReflectingBoundary;

        if (this->projectToAbsorbingBoundary(absorbingBoundaryPt, absorbingBoundaryNormal,
                                             distanceToAbsorbingBoundary, computeSignedDistance)) {
            x = absorbingBoundaryPt;
            normal = absorbingBoundaryNormal;
            distance = distanceToAbsorbingBoundary;
            didProject = true;
        }

        if (this->projectToReflectingBoundary(reflectingBoundaryPt, reflectingBoundaryNormal,
                                              distanceToReflectingBoundary, computeSignedDistance)) {
            if (std::fabs(distanceToReflectingBoundary) < std::fabs(distance)) {
                x = reflectingBoundaryPt;
                normal = reflectingBoundaryNormal;
                distance = distanceToReflectingBoundary;
            }

            didProject = true;
        }

        if (!didProject) distance = 0.0f;
        return didProject;
    };
    offsetPointAlongDirection = [this](const Vector<DIM>& x, const Vector<DIM>& dir) -> Vector<DIM> {
        if (this->departureOffset < 0.0f) return offsetPointAlongDirectionImpl<DIM>(x, dir);

        Vector<DIM> y = x + this->departureOffset*dir;
        return this->containOffsetPoints ? this->pushInsideReflectingBoundary(y, this->departureOffset) : y;
    };
    offsetPointForVisibility = [this](const Vector<DIM>& x, const Vector<DIM>& dir) -> Vector<DIM> {
        if (this->visibilityOffset < 0.0f) return offsetPointAlongDirectionImpl<DIM>(x, dir);

        Vector<DIM> y = x + this->visibilityOffset*dir;
        return this->containOffsetPoints ? this->pushInsideReflectingBoundary(y, this->visibilityOffset) : y;
    };
    pushInsideReflectingBoundary = [](const Vector<DIM>& x, float depth) -> Vector<DIM> {
        return x;
    };
    intersectAbsorbingBoundary = [](const Vector<DIM>& origin, const Vector<DIM>& normal,
                                    const Vector<DIM>& dir, float tMax, bool onAbsorbingBoundary,
                                    IntersectionPoint<DIM>& intersectionPt) -> bool {
        return false;
    };
    intersectReflectingBoundary = [](const Vector<DIM>& origin, const Vector<DIM>& normal,
                                     const Vector<DIM>& dir, float tMax, bool onReflectingBoundary,
                                     IntersectionPoint<DIM>& intersectionPt) -> bool {
        return false;
    };
    intersectBoundary = [this](const Vector<DIM>& origin, const Vector<DIM>& normal,
                               const Vector<DIM>& dir, float tMax,
                               bool onAbsorbingBoundary, bool onReflectingBoundary,
                               IntersectionPoint<DIM>& intersectionPt) -> bool {
        IntersectionPoint<DIM> absorbingBoundaryIntersectionPt;
        bool intersectedAbsorbingBoundary = this->intersectAbsorbingBoundary(
            origin, normal, dir, tMax, onAbsorbingBoundary, absorbingBoundaryIntersectionPt);

        IntersectionPoint<DIM> reflectingBoundaryIntersectionPt;
        bool intersectedReflectingBoundary = this->intersectReflectingBoundary(
            origin, normal, dir, tMax, onReflectingBoundary, reflectingBoundaryIntersectionPt);

        if (intersectedAbsorbingBoundary && intersectedReflectingBoundary) {
            if (absorbingBoundaryIntersectionPt.dist < reflectingBoundaryIntersectionPt.dist) {
                intersectionPt = absorbingBoundaryIntersectionPt;

            } else {
                intersectionPt = reflectingBoundaryIntersectionPt;
            }

        } else if (intersectedAbsorbingBoundary) {
            intersectionPt = absorbingBoundaryIntersectionPt;

        } else if (intersectedReflectingBoundary) {
            intersectionPt = reflectingBoundaryIntersectionPt;
        }

        return intersectedAbsorbingBoundary || intersectedReflectingBoundary;
    };
    intersectAbsorbingBoundaryAllHits = [](const Vector<DIM>& origin, const Vector<DIM>& normal,
                                           const Vector<DIM>& dir, float tMax, bool onAbsorbingBoundary,
                                           std::vector<IntersectionPoint<DIM>>& intersectionPts) -> int {
        intersectionPts.clear();
        return 0;
    };
    intersectReflectingBoundaryAllHits = [](const Vector<DIM>& origin, const Vector<DIM>& normal,
                                            const Vector<DIM>& dir, float tMax, bool onReflectingBoundary,
                                            std::vector<IntersectionPoint<DIM>>& intersectionPts) -> int {
        intersectionPts.clear();
        return 0;
    };
    intersectBoundaryAllHits = [this](const Vector<DIM>& origin, const Vector<DIM>& normal,
                                      const Vector<DIM>& dir, float tMax,
                                      bool onAbsorbingBoundary, bool onReflectingBoundary,
                                      std::vector<IntersectionPoint<DIM>>& intersectionPts) -> int {
        std::vector<IntersectionPoint<DIM>> absorbingBoundaryIntersectionPts;
        int nAbsorbingBoundaryIntersections = this->intersectAbsorbingBoundaryAllHits(
            origin, normal, dir, tMax, onAbsorbingBoundary, absorbingBoundaryIntersectionPts);

        std::vector<IntersectionPoint<DIM>> reflectingBoundaryIntersectionPts;
        int nReflectingBoundaryIntersections = this->intersectReflectingBoundaryAllHits(
            origin, normal, dir, tMax, onReflectingBoundary, reflectingBoundaryIntersectionPts);

        intersectionPts.clear();
        intersectionPts.insert(intersectionPts.end(), absorbingBoundaryIntersectionPts.begin(),
                               absorbingBoundaryIntersectionPts.end());
        intersectionPts.insert(intersectionPts.end(), reflectingBoundaryIntersectionPts.begin(),
                               reflectingBoundaryIntersectionPts.end());

        return nAbsorbingBoundaryIntersections + nReflectingBoundaryIntersections;
    };
    intersectsWithReflectingBoundary = [](const Vector<DIM>& xi, const Vector<DIM>& xj,
                                          const Vector<DIM>& ni, const Vector<DIM>& nj,
                                          bool offseti, bool offsetj) -> bool {
        return false;
    };
    sampleReflectingBoundary = [](const Vector<DIM>& x, float radius, const Vector<DIM>& randNums,
                                  BoundarySample<DIM>& boundarySample) -> bool {
        return false;
    };
    computeStarRadiusForReflectingBoundary = [](const Vector<DIM>& x, float minRadius, float maxRadius,
                                                float silhouettePrecision, bool flipNormalOrientation) -> float {
        return maxRadius;
    };
    insideDomain = [this](const Vector<DIM>& x) -> bool {
        if (!this->domainIsWatertight) return true;
        bool isInside = true;
        Vector<DIM> zero = Vector<DIM>::Zero();
        for (size_t i = 0; i < DIM; i++) {
            Vector<DIM> dir = zero;
            dir(i) = 1.0f;
            std::vector<IntersectionPoint<DIM>> is;
            int hits = this->intersectBoundaryAllHits(x, zero, dir, std::numeric_limits<float>::max(),
                                                      false, false, is);
            isInside = isInside && (hits%2 == 1);
        }

        return isInside; // return this->computeDistToBoundary(x, true) < 0.0f;
    };
    insideBoundingDomain = [this](const Vector<DIM>& x) -> bool {
        return (x.array() >= this->domainMin.array()).all() &&
               (x.array() <= this->domainMax.array()).all();
    };
    outsideBoundingDomain = [this](const Vector<DIM>& x) -> bool {
        return (x.array() < this->domainMin.array()).any() ||
               (x.array() > this->domainMax.array()).any();
    };
    computeAbsorbingBoundarySignedVolume = []() -> float {
        return 0.0f;
    };
    computeReflectingBoundarySignedVolume = []() -> float {
        return 0.0f;
    };
    computeDomainSignedVolume = [this]() -> float {
        return this->computeAbsorbingBoundarySignedVolume() +
               this->computeReflectingBoundarySignedVolume();
    };
}

} // zombie
