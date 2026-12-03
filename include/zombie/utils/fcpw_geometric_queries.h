// This file provides utility functions to load 2D or 3D boundary meshes from OBJ files,
// normalize mesh positions to lie within a unit sphere, swap indices to flip mesh orientation,
// and compute the bounding box of a mesh. The FcpwBoundaryHandler class builds an acceleration
// structure to perform geometric queries against a mesh, while the 'populateGeometricQueriesForBoundary'
// functions populate the GeometricQueries structure using FcpwBoundaryHandler objects for the
// absorbing (Dirichlet) and reflecting (Neumann or Robin) boundaries.

#pragma once

#include <zombie/core/distributions.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <fcpw/utilities/scene_loader.h>
#include <zombie/utils/sdf_grid_geometric_queries.h>
#include <zombie/utils/reflectance_boundary_bvh/baseline.h>
#ifdef FCPW_USE_ENOKI
    #include <zombie/utils/reflectance_boundary_bvh/mbvh.h>
#else
    #include <zombie/utils/reflectance_boundary_bvh/bvh.h>
#endif
#include <zombie/utils/reflectance_boundary_bvh/robin_bounds.h>

namespace zombie {

// loads 2D or 3D boundary mesh from OBJ file
template <size_t DIM>
void loadBoundaryMesh(const std::string& objFile,
                      std::vector<Vector<DIM>>& positions,
                      std::vector<Vectori<DIM>>& indices);
template <size_t DIM>
void loadTexturedBoundaryMesh(const std::string& objFile,
                              std::vector<Vector<DIM>>& positions,
                              std::vector<Vector<DIM-1>>& textureCoordinates,
                              std::vector<Vectori<DIM>>& indices,
                              std::vector<Vectori<DIM>>& textureIndices);

// mesh utility functions
template <size_t DIM>
void normalize(std::vector<Vector<DIM>>& positions);

template <size_t DIM>
void applyShift(const Vector<DIM>& shift, std::vector<Vector<DIM>>& positions);

template <size_t DIM>
void flipOrientation(std::vector<Vectori<DIM>>& indices);

template <size_t DIM>
std::pair<Vector<DIM>, Vector<DIM>> computeBoundingBox(const std::vector<Vector<DIM>>& positions,
                                                       bool makeSquare, float scale);

template <size_t DIM>
void addBoundingBoxToBoundaryMesh(const Vector<DIM>& boundingBoxMin,
                                  const Vector<DIM>& boundingBoxMax,
                                  std::vector<Vector<DIM>>& positions,
                                  std::vector<Vectori<DIM>>& indices);

template <size_t DIM>
float computeSignedVolume(const std::vector<Vector<DIM>>& boundaryPositions,
                          const std::vector<Vectori<DIM>>& boundaryIndices);

// partitions a boundary mesh into absorbing and reflecting parts using primitive centroids---
// this assumes the boundary discretization is perfectly adapted to the boundary conditions,
// which isn't always a correct assumption
template <size_t DIM>
void partitionBoundaryMesh(std::function<bool(const Vector<DIM>&)> onReflectingBoundary,
                           const std::vector<Vector<DIM>>& positions,
                           const std::vector<Vectori<DIM>>& indices,
                           std::vector<Vector<DIM>>& absorbingPositions,
                           std::vector<Vectori<DIM>>& absorbingIndices,
                           std::vector<Vector<DIM>>& reflectingPositions,
                           std::vector<Vectori<DIM>>& reflectingIndices);

// Helper classes to build acceleration structures for performing geometric queries such as
// ray intersections, closest points, etc. against boundary meshes with Dirichlet, Neumann
// and Robin conditions.
template <size_t DIM>
class FcpwDirichletBoundaryHandler {
public:
    // constructor
    FcpwDirichletBoundaryHandler();

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions and indices. Uses a simple list of mesh faces for brute-force geometric
    // queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector<DIM>>& positions,
                                    const std::vector<Vectori<DIM>>& indices,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true);
};

template <size_t DIM>
class FcpwNeumannBoundaryHandler {
public:
    // constructor
    FcpwNeumannBoundaryHandler();

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions and indices. Uses a simple list of mesh faces for brute-force geometric
    // queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector<DIM>>& positions,
                                    const std::vector<Vectori<DIM>>& indices,
                                    std::function<bool(float, int)> ignoreCandidateSilhouette,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true);
};

template <size_t DIM>
class FcpwRobinBoundaryHandler {
public:
    // constructor
    FcpwRobinBoundaryHandler();

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions, indices, and min and max absolute coefficient values per mesh face.
    // Uses a simple list of mesh faces for brute-force geometric queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector<DIM>>& positions,
                                    const std::vector<Vectori<DIM>>& indices,
                                    std::function<bool(float, int)> ignoreCandidateSilhouette,
                                    const std::vector<float>& minRobinCoeffValues,
                                    const std::vector<float>& maxRobinCoeffValues,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true);

    // updates the Robin coefficients on the boundary mesh
    void updateCoefficientValues(const std::vector<float>& minRobinCoeffValues,
                                 const std::vector<float>& maxRobinCoeffValues);
};

inline std::function<bool(float, int)> getIgnoreCandidateSilhouetteCallback(bool solveDoubleSided=false,
                                                                            float silhouettePrecision=1e-3f);

template <size_t DIM>
void populateSdfGrid(FcpwDirichletBoundaryHandler<DIM>& dirichletBoundaryHandler,
                     SdfGrid<DIM>& sdfGrid, const Vectori<DIM>& gridShape,
                     bool computeUnsignedDistance=false);

// populates the GeometricQueries structure
template <size_t DIM>
void populateGeometricQueriesForDirichletBoundary(FcpwDirichletBoundaryHandler<DIM>& dirichletBoundaryHandler,
                                                  GeometricQueries<DIM>& geometricQueries);
template <size_t DIM>
void populateGeometricQueriesForNeumannBoundary(FcpwNeumannBoundaryHandler<DIM>& neumannBoundaryHandler,
                                                std::function<float(float)> branchTraversalWeight,
                                                GeometricQueries<DIM>& geometricQueries);
template <size_t DIM>
void populateGeometricQueriesForRobinBoundary(FcpwRobinBoundaryHandler<DIM>& robinBoundaryHandler,
                                              std::function<float(float)> branchTraversalWeight,
                                              GeometricQueries<DIM>& geometricQueries);

inline std::function<float(float)> getBranchTraversalWeightCallback(float minRadialDist=1e-2f);

// returns Robin condition and coefficient callbacks that are constant on each face of the boundary
// mesh of a Robin boundary handler (line segments in 2D, triangles in 3D). Values are given per face,
// in the same order as the indices passed to buildAccelerationStructure. A callback returns the value
// of the face closest to the query point, found with the handler's acceleration structure; the same
// value is returned on both sides of a face. At points equidistant to several faces (e.g., on a shared
// edge or vertex), the value of one of those faces is returned.
// NOTE: the returned callbacks reference the boundary handler, which must be kept alive (and must not
// be rebuilt) while the callbacks are in use.
template <typename T, size_t DIM>
std::function<T(const Vector<DIM>&, const Vector<DIM>&, bool)> getPerFaceRobinCallback(
    FcpwRobinBoundaryHandler<DIM>& robinBoundaryHandler, const std::vector<T>& values);
template <size_t DIM>
std::function<float(const Vector<DIM>&, const Vector<DIM>&, bool)> getPerFaceRobinCoefficientCallback(
    FcpwRobinBoundaryHandler<DIM>& robinBoundaryHandler, const std::vector<float>& values);

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Implementation
// FUTURE: BVH refit

template <size_t DIM>
void loadBoundaryMesh(const std::string& objFile,
                      std::vector<Vector<DIM>>& positions,
                      std::vector<Vectori<DIM>>& indices)
{
    std::cerr << "loadBoundaryMesh: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <>
inline void loadBoundaryMesh<2>(const std::string& objFile,
                                std::vector<Vector2>& positions,
                                std::vector<Vector2i>& indices)
{
    // load file
    fcpw::PolygonSoup<2> soup;
    fcpw::loadLineSegmentSoupFromOBJFile(objFile, soup);

    // collect mesh positions and indices
    positions = soup.positions;
    indices.clear();
    int L = (int)soup.indices.size()/2;

    for (int l = 0; l < L; l++) {
        size_t i = soup.indices[2*l + 0];
        size_t j = soup.indices[2*l + 1];

        indices.emplace_back(Vector2i(i, j));
    }
}

template <>
inline void loadBoundaryMesh<3>(const std::string& objFile,
                                std::vector<Vector3>& positions,
                                std::vector<Vector3i>& indices)
{
    // load file
    fcpw::PolygonSoup<3> soup;
    fcpw::loadTriangleSoupFromOBJFile(objFile, soup);

    // collect mesh positions and indices
    positions = soup.positions;
    indices.clear();
    int T = (int)soup.indices.size()/3;

    for (int t = 0; t < T; t++) {
        size_t i = soup.indices[3*t + 0];
        size_t j = soup.indices[3*t + 1];
        size_t k = soup.indices[3*t + 2];

        indices.emplace_back(Vector3i(i, j, k));
    }
}

template <size_t DIM>
void loadTexturedBoundaryMesh(const std::string& objFile,
                              std::vector<Vector<DIM>>& positions,
                              std::vector<Vector<DIM-1>>& textureCoordinates,
                              std::vector<Vectori<DIM>>& indices,
                              std::vector<Vectori<DIM>>& textureIndices)
{
    std::cerr << "loadTexturedBoundaryMesh: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <>
inline void loadTexturedBoundaryMesh<3>(const std::string& objFile,
                                        std::vector<Vector3>& positions,
                                        std::vector<Vector2>& textureCoordinates,
                                        std::vector<Vector3i>& indices,
                                        std::vector<Vector3i>& textureIndices)
{
    // load file
    fcpw::PolygonSoup<3> soup;
    fcpw::loadTriangleSoupFromOBJFile(objFile, soup);

    // collect mesh positions, texture coordinates and indices
    positions = soup.positions;
    textureCoordinates = soup.textureCoordinates;
    indices.clear();
    textureIndices.clear();
    int T = (int)soup.indices.size()/3;

    for (int t = 0; t < T; t++) {
        size_t i = soup.indices[3*t + 0];
        size_t j = soup.indices[3*t + 1];
        size_t k = soup.indices[3*t + 2];
        size_t ti = soup.tIndices[3*t + 0];
        size_t tj = soup.tIndices[3*t + 1];
        size_t tk = soup.tIndices[3*t + 2];

        indices.emplace_back(Vector3i(i, j, k));
        textureIndices.emplace_back(Vector3i(ti, tj, tk));
    }
}

template <size_t DIM>
void normalize(std::vector<Vector<DIM>>& positions)
{
    int V = (int)positions.size();
    Vector<DIM> cm = Vector<DIM>::Zero();
    for (int i = 0; i < V; i++) {
        cm += positions[i];
    }

    cm /= V;
    float radius = 0.0f;
    for (int i = 0; i < V; i++) {
        positions[i] -= cm;
        radius = std::max(radius, positions[i].norm());
    }

    for (int i = 0; i < V; i++) {
        positions[i] /= radius;
    }
}

template <size_t DIM>
void applyShift(const Vector<DIM>& shift, std::vector<Vector<DIM>>& positions)
{
    for (int i = 0; i < (int)positions.size(); i++) {
        positions[i] += shift;
    }
}

template <size_t DIM>
void flipOrientation(std::vector<Vectori<DIM>>& indices)
{
    for (int i = 0; i < (int)indices.size(); i++) {
        std::swap(indices[i][0], indices[i][1]);
    }
}

template <size_t DIM>
std::pair<Vector<DIM>, Vector<DIM>> computeBoundingBox(const std::vector<Vector<DIM>>& positions,
                                                       bool makeSquare, float scale)
{
    int nPositions = (int)positions.size();
    Vector<DIM> cm = Vector<DIM>::Zero();
    for (int i = 0; i < nPositions; i++) {
        cm += positions[i];
    }

    cm /= nPositions;
    fcpw::BoundingBox<DIM> bbox;
    for (int i = 0; i < nPositions; i++) {
        Vector<DIM> p = (positions[i] - cm)*scale + cm;
        bbox.expandToInclude(p);
    }

    if (makeSquare) {
        Vector<DIM> center = bbox.centroid();
        Vector<DIM> extent = bbox.extent();
        float maxCoeff = 0.5f*extent.maxCoeff();
        bbox.pMin = center - Vector<DIM>::Constant(maxCoeff);
        bbox.pMax = center + Vector<DIM>::Constant(maxCoeff);
    }

    return std::make_pair(bbox.pMin, bbox.pMax);
}

template <size_t DIM>
void buildBoundingBoxMesh(const Vector<DIM>& boundingBoxMin,
                          const Vector<DIM>& boundingBoxMax,
                          std::vector<Vector<DIM>>& positions,
                          std::vector<Vectori<DIM>>& indices)
{
    // do nothing
}

template <>
inline void buildBoundingBoxMesh<2>(const Vector2& boundingBoxMin,
                                    const Vector2& boundingBoxMax,
                                    std::vector<Vector2>& positions,
                                    std::vector<Vector2i>& indices)
{
    positions.clear();
    positions.emplace_back(boundingBoxMin);
    positions.emplace_back(Vector2(boundingBoxMax(0), boundingBoxMin(1)));
    positions.emplace_back(boundingBoxMax);
    positions.emplace_back(Vector2(boundingBoxMin(0), boundingBoxMax(1)));

    indices.clear();
    indices.emplace_back(Vector2i(0, 1));
    indices.emplace_back(Vector2i(1, 2));
    indices.emplace_back(Vector2i(2, 3));
    indices.emplace_back(Vector2i(3, 0));
}

template <>
inline void buildBoundingBoxMesh<3>(const Vector3& boundingBoxMin,
                                    const Vector3& boundingBoxMax,
                                    std::vector<Vector3>& positions,
                                    std::vector<Vector3i>& indices)
{
    positions.clear();
    positions.emplace_back(boundingBoxMin);
    positions.emplace_back(Vector3(boundingBoxMax(0), boundingBoxMin(1), boundingBoxMin(2)));
    positions.emplace_back(Vector3(boundingBoxMax(0), boundingBoxMax(1), boundingBoxMin(2)));
    positions.emplace_back(Vector3(boundingBoxMin(0), boundingBoxMax(1), boundingBoxMin(2)));
    positions.emplace_back(Vector3(boundingBoxMin(0), boundingBoxMin(1), boundingBoxMax(2)));
    positions.emplace_back(Vector3(boundingBoxMax(0), boundingBoxMin(1), boundingBoxMax(2)));
    positions.emplace_back(boundingBoxMax);
    positions.emplace_back(Vector3(boundingBoxMin(0), boundingBoxMax(1), boundingBoxMax(2)));

    indices.clear();
    indices.emplace_back(Vector3i(0, 2, 1));
    indices.emplace_back(Vector3i(0, 3, 2));
    indices.emplace_back(Vector3i(0, 5, 4));
    indices.emplace_back(Vector3i(0, 1, 5));
    indices.emplace_back(Vector3i(0, 7, 3));
    indices.emplace_back(Vector3i(0, 4, 7));
    indices.emplace_back(Vector3i(6, 7, 4));
    indices.emplace_back(Vector3i(6, 4, 5));
    indices.emplace_back(Vector3i(6, 5, 1));
    indices.emplace_back(Vector3i(6, 1, 2));
    indices.emplace_back(Vector3i(6, 2, 3));
    indices.emplace_back(Vector3i(6, 3, 7));
}

template <size_t DIM>
void addBoundingBoxToBoundaryMesh(const Vector<DIM>& boundingBoxMin,
                                  const Vector<DIM>& boundingBoxMax,
                                  std::vector<Vector<DIM>>& positions,
                                  std::vector<Vectori<DIM>>& indices)
{
    // build box
    std::vector<Vector<DIM>> boxPositions;
    std::vector<Vectori<DIM>> boxIndices;
    buildBoundingBoxMesh<DIM>(boundingBoxMin, boundingBoxMax, boxPositions, boxIndices);

    // append box positions and indices
    int V = (int)positions.size();
    for (int i = 0; i < (int)boxPositions.size(); i++) {
        positions.emplace_back(boxPositions[i]);
    }

    for (int i = 0; i < (int)boxIndices.size(); i++) {
        Vectori<DIM> boxIndex = boxIndices[i];
        for (int j = 0; j < DIM; j++) {
            boxIndex[j] += V;
        }

        indices.emplace_back(boxIndex);
    }
}

template <size_t DIM>
Vector<DIM> computePrimitiveMidpoint(const std::vector<Vector<DIM>>& positions,
                                     const std::vector<Vectori<DIM>>& indices,
                                     size_t primitiveIndex)
{
    Vector<DIM> pMid = Vector<DIM>::Zero();
    for (int j = 0; j < DIM; j++) {
        int vIndex = indices[primitiveIndex][j];
        const Vector<DIM>& p = positions[vIndex];

        pMid += p;
    }

    return pMid/DIM;
}

template <size_t DIM>
float computeSignedVolume(const std::vector<Vector<DIM>>& boundaryPositions,
                          const std::vector<Vectori<DIM>>& boundaryIndices)
{
    std::cerr << "computeSignedVolume: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);

    return 0.0f;
}

template <>
inline float computeSignedVolume<2>(const std::vector<Vector2>& boundaryPositions,
                                    const std::vector<Vector2i>& boundaryIndices)
{
    float volume = 0.0f;
    for (const auto& index: boundaryIndices) {
        Vector2 p0 = boundaryPositions[index(0)];
        Vector2 p1 = boundaryPositions[index(1)];
        volume += 0.5f*(p0[0]*p1[1] - p0[1]*p1[0]);
    }

    return volume;
}

template <>
inline float computeSignedVolume<3>(const std::vector<Vector3>& boundaryPositions,
                                    const std::vector<Vector3i>& boundaryIndices)
{
    float volume = 0.0f;
    for (const auto& index: boundaryIndices) {
        Vector3 p0 = boundaryPositions[index(0)];
        Vector3 p1 = boundaryPositions[index(1)];
        Vector3 p2 = boundaryPositions[index(2)];
        volume += p0.cross(p1).dot(p2)/6.0f;
    }

    return volume;
}

template <size_t DIM>
void partitionBoundaryMesh(std::function<bool(const Vector<DIM>&)> onReflectingBoundary,
                           const std::vector<Vector<DIM>>& positions,
                           const std::vector<Vectori<DIM>>& indices,
                           std::vector<Vector<DIM>>& absorbingPositions,
                           std::vector<Vectori<DIM>>& absorbingIndices,
                           std::vector<Vector<DIM>>& reflectingPositions,
                           std::vector<Vectori<DIM>>& reflectingIndices)
{
    Vectori<DIM> index = Vectori<DIM>::Constant(-1);
    std::unordered_map<size_t, size_t> absorbingBoundaryMap, reflectingBoundaryMap;
    absorbingPositions.clear();
    absorbingIndices.clear();
    reflectingPositions.clear();
    reflectingIndices.clear();

    for (int i = 0; i < (int)indices.size(); i++) {
        Vector<DIM> pMid = computePrimitiveMidpoint<DIM>(positions, indices, i);

        if (onReflectingBoundary(pMid)) {
            for (int j = 0; j < DIM; j++) {
                int vIndex = indices[i][j];
                const Vector<DIM>& p = positions[vIndex];

                if (reflectingBoundaryMap.find(vIndex) == reflectingBoundaryMap.end()) {
                    reflectingBoundaryMap[vIndex] = reflectingPositions.size();
                    reflectingPositions.emplace_back(p);
                }

                index[j] = reflectingBoundaryMap[vIndex];
            }

            reflectingIndices.emplace_back(index);

        } else {
            for (int j = 0; j < DIM; j++) {
                int vIndex = indices[i][j];
                const Vector<DIM>& p = positions[vIndex];

                if (absorbingBoundaryMap.find(vIndex) == absorbingBoundaryMap.end()) {
                    absorbingBoundaryMap[vIndex] = absorbingPositions.size();
                    absorbingPositions.emplace_back(p);
                }

                index[j] = absorbingBoundaryMap[vIndex];
            }

            absorbingIndices.emplace_back(index);
        }
    }
}

template <size_t DIM>
FcpwDirichletBoundaryHandler<DIM>::FcpwDirichletBoundaryHandler()
{
    std::cerr << "FcpwDirichletBoundaryHandler: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <size_t DIM>
void FcpwDirichletBoundaryHandler<DIM>::buildAccelerationStructure(const std::vector<Vector<DIM>>& positions,
                                                                   const std::vector<Vectori<DIM>>& indices,
                                                                   bool buildBvh, bool enableBvhVectorization, bool printStats)
{
    std::cerr << "FcpwDirichletBoundaryHandler::buildAccelerationStructure: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <>
class FcpwDirichletBoundaryHandler<2> {
public:
    // constructor
    FcpwDirichletBoundaryHandler() {}

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions and indices. Uses a simple list of mesh faces for brute-force geometric
    // queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector2>& positions,
                                    const std::vector<Vector2i>& indices,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true) {
        if (positions.size() > 0) {
            // load positions and indices
            scene.setObjectCount(1);
            scene.setObjectVertices(positions, 0);
            scene.setObjectLineSegments(indices, 0);
            
            // build aggregate
            fcpw::AggregateType aggregateType = buildBvh ?
                                                fcpw::AggregateType::Bvh_SurfaceArea :
                                                fcpw::AggregateType::Baseline;
            scene.build(aggregateType, enableBvhVectorization, printStats, true);
        }
    }

    // member
    fcpw::Scene<2> scene;
};

template <>
class FcpwDirichletBoundaryHandler<3> {
public:
    // constructor
    FcpwDirichletBoundaryHandler() {}

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions and indices. Uses a simple list of mesh faces for brute-force geometric
    // queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector3>& positions,
                                    const std::vector<Vector3i>& indices,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true) {
        if (positions.size() > 0) {
            // load positions and indices
            scene.setObjectCount(1);
            scene.setObjectVertices(positions, 0);
            scene.setObjectTriangles(indices, 0);

            // build aggregate
            fcpw::AggregateType aggregateType = buildBvh ?
                                                fcpw::AggregateType::Bvh_SurfaceArea :
                                                fcpw::AggregateType::Baseline;
            scene.build(aggregateType, enableBvhVectorization, printStats, true);
        }
    }

    // member
    fcpw::Scene<3> scene;
};

template <size_t DIM>
FcpwNeumannBoundaryHandler<DIM>::FcpwNeumannBoundaryHandler()
{
    std::cerr << "FcpwNeumannBoundaryHandler: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <size_t DIM>
void FcpwNeumannBoundaryHandler<DIM>::buildAccelerationStructure(const std::vector<Vector<DIM>>& positions,
                                                                 const std::vector<Vectori<DIM>>& indices,
                                                                 std::function<bool(float, int)> ignoreCandidateSilhouette,
                                                                 bool buildBvh, bool enableBvhVectorization, bool printStats)
{
    std::cerr << "FcpwNeumannBoundaryHandler::buildAccelerationStructure: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <>
class FcpwNeumannBoundaryHandler<2> {
public:
    // constructor
    FcpwNeumannBoundaryHandler() {}

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions and indices. Uses a simple list of mesh faces for brute-force geometric
    // queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector2>& positions,
                                    const std::vector<Vector2i>& indices,
                                    std::function<bool(float, int)> ignoreCandidateSilhouette,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true) {
        if (positions.size() > 0) {
            // load positions and indices
            scene.setObjectCount(1);
            scene.setObjectVertices(positions, 0);
            scene.setObjectLineSegments(indices, 0);

            // compute silhouettes
            scene.computeSilhouettes(ignoreCandidateSilhouette);
            
            // build aggregate
            fcpw::AggregateType aggregateType = buildBvh ?
                                                fcpw::AggregateType::Bvh_SurfaceArea :
                                                fcpw::AggregateType::Baseline;
            scene.build(aggregateType, enableBvhVectorization, printStats, true);
        }
    }

    // member
    fcpw::Scene<2> scene;
};

template <>
class FcpwNeumannBoundaryHandler<3> {
public:
    // constructor
    FcpwNeumannBoundaryHandler() {}

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions and indices. Uses a simple list of mesh faces for brute-force geometric
    // queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector3>& positions,
                                    const std::vector<Vector3i>& indices,
                                    std::function<bool(float, int)> ignoreCandidateSilhouette,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true) {
        if (positions.size() > 0) {
            // load positions and indices
            scene.setObjectCount(1);
            scene.setObjectVertices(positions, 0);
            scene.setObjectTriangles(indices, 0);

            // compute silhouettes
            scene.computeSilhouettes(ignoreCandidateSilhouette);
            
            // build aggregate
            fcpw::AggregateType aggregateType = buildBvh ?
                                                fcpw::AggregateType::Bvh_SurfaceArea :
                                                fcpw::AggregateType::Baseline;
            scene.build(aggregateType, enableBvhVectorization, printStats, true);
        }
    }

    // member
    fcpw::Scene<3> scene;
};

template <size_t DIM>
FcpwRobinBoundaryHandler<DIM>::FcpwRobinBoundaryHandler()
{
    std::cerr << "FcpwRobinBoundaryHandler: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <size_t DIM>
void FcpwRobinBoundaryHandler<DIM>::buildAccelerationStructure(const std::vector<Vector<DIM>>& positions,
                                                               const std::vector<Vectori<DIM>>& indices,
                                                               std::function<bool(float, int)> ignoreCandidateSilhouette,
                                                               const std::vector<float>& minRobinCoeffValues,
                                                               const std::vector<float>& maxRobinCoeffValues,
                                                               bool buildBvh, bool enableBvhVectorization, bool printStats)
{
    std::cerr << "FcpwRobinBoundaryHandler::buildAccelerationStructure: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <size_t DIM>
void FcpwRobinBoundaryHandler<DIM>::updateCoefficientValues(const std::vector<float>& minRobinCoeffValues,
                                                            const std::vector<float>& maxRobinCoeffValues)
{
    std::cerr << "FcpwRobinBoundaryHandler::updateCoefficientValues: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <>
class FcpwRobinBoundaryHandler<2> {
public:
    // constructor
    FcpwRobinBoundaryHandler() {
        baseline = nullptr;
        bvh = nullptr;
#ifdef FCPW_USE_ENOKI
        mbvh = nullptr;
#endif
    }

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions, indices, and min and max absolute coefficient values per mesh face.
    // Uses a simple list of mesh faces for brute-force geometric queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector2>& positions,
                                    const std::vector<Vector2i>& indices,
                                    std::function<bool(float, int)> ignoreCandidateSilhouette,
                                    const std::vector<float>& minRobinCoeffValues,
                                    const std::vector<float>& maxRobinCoeffValues,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true) {
        if (positions.size() > 0) {
            struct VertexFaceAdjacency {
                VertexFaceAdjacency(): adjacentFaceIndices{-1, -1} {}
                int adjacentFaceIndices[2];
            };

            // set the vertex and line segment count
            int V = (int)positions.size();
            int L = (int)indices.size();
            if (minRobinCoeffValues.size() != L || maxRobinCoeffValues.size() != L) {
                std::cerr << "FcpwRobinBoundaryHandler<2>::buildAccelerationStructure: invalid Robin coefficient sizes!" << std::endl;
                exit(EXIT_FAILURE);
            }

            std::vector<VertexFaceAdjacency> vertexTable(V);
            soup.positions = positions;
            soup.indices.resize(2*L);
            lineSegments.resize(L);
            lineSegmentPtrs.resize(L, nullptr);

            // update soup and line segment indices
            for (int i = 0; i < L; i++) {
                ReflectanceLineSegment<PrimitiveBound>& lineSegment = lineSegments[i];
                lineSegmentPtrs[i] = &lineSegment;
                lineSegment.soup = &soup;
                lineSegment.setIndex(i);
                lineSegment.minCoefficientValue = minRobinCoeffValues[i];
                lineSegment.maxCoefficientValue = maxRobinCoeffValues[i];

                for (int j = 0; j < 2; j++) {
                    int vIndex = (int)indices[i][j];
                    VertexFaceAdjacency& v = vertexTable[vIndex];
                    v.adjacentFaceIndices[1 - j] = i;

                    soup.indices[2*i + j] = vIndex;
                    lineSegment.indices[j] = vIndex;
                }
            }

            // compute adjacent normals for line segment primitives
            for (int i = 0; i < L; i++) {
                ReflectanceLineSegment<PrimitiveBound>& lineSegment = lineSegments[i];
                Vector2 n0 = lineSegment.normal(true);

                for (int j = 0; j < 2; j++) {
                    int vIndex = (int)indices[i][j];
                    const VertexFaceAdjacency& v = vertexTable[vIndex];
                    int adjacentFaceIndex = v.adjacentFaceIndices[j];

                    if (adjacentFaceIndex != -1) {
                        lineSegment.hasAdjacentFace[j] = true;
                        lineSegment.n[j] = lineSegments[adjacentFaceIndex].normal(true);

                    } else {
                        lineSegment.hasAdjacentFace[j] = false;
                    }

                    if (ignoreCandidateSilhouette && lineSegment.hasAdjacentFace[j]) {
                        const Vector2& nj = lineSegment.n[j];
                        float det = n0[0]*nj[1] - n0[1]*nj[0];
                        float sign = j == 0 ? 1.0f : -1.0f;

                        lineSegment.ignoreAdjacentFace[j] = ignoreCandidateSilhouette(det*sign, lineSegment.getIndex());

                    } else {
                        lineSegment.ignoreAdjacentFace[j] = false;
                    }
                }
            }

            // build aggregate
            if (buildBvh) {
                if (enableBvhVectorization) {
#ifdef FCPW_USE_ENOKI
                    bvh = createReflectanceBvh<2, ReflectanceLineSegment<PrimitiveBound>, NodeBound>(soup, lineSegmentPtrs, silhouettePtrsStub,
                                                                                                     printStats, true, FCPW_SIMD_WIDTH);
                    mbvh = createVectorizedReflectanceBvh<2, ReflectanceLineSegment<PrimitiveBound>, WideNodeBound, NodeBound>(
                                                                                                     bvh.get(), lineSegmentPtrs,
                                                                                                     silhouettePtrsStub, printStats);
#else
                    bvh = createReflectanceBvh<2, ReflectanceLineSegment<PrimitiveBound>, NodeBound>(soup, lineSegmentPtrs, silhouettePtrsStub, printStats);
#endif
                } else {
                    bvh = createReflectanceBvh<2, ReflectanceLineSegment<PrimitiveBound>, NodeBound>(soup, lineSegmentPtrs, silhouettePtrsStub, printStats);
                }

            } else {
                baseline = createReflectanceBaseline<2, ReflectanceLineSegment<PrimitiveBound>>(lineSegmentPtrs, silhouettePtrsStub);
            }
        }
    }

    // updates the Robin coefficients on the boundary mesh
    void updateCoefficientValues(const std::vector<float>& minRobinCoeffValues,
                                 const std::vector<float>& maxRobinCoeffValues) {
        if (baseline) {
            baseline->updateCoefficientValues(minRobinCoeffValues, maxRobinCoeffValues);

#ifdef FCPW_USE_ENOKI
        } else if (mbvh) {
            mbvh->updateCoefficientValues(minRobinCoeffValues, maxRobinCoeffValues);
#endif
        } else if (bvh) {
            bvh->updateCoefficientValues(minRobinCoeffValues, maxRobinCoeffValues);
        }
    }

    // members
    typedef RobinLineSegmentBound PrimitiveBound;
    typedef RobinBvhNodeBound<2> NodeBound;
    std::unique_ptr<ReflectanceBaseline<2, ReflectanceLineSegment<PrimitiveBound>>> baseline;
    std::unique_ptr<ReflectanceBvh<2, ReflectanceBvhNode<2>, ReflectanceLineSegment<PrimitiveBound>, NodeBound>> bvh;
#ifdef FCPW_USE_ENOKI
    typedef RobinMbvhNodeBound<2> WideNodeBound;
    std::unique_ptr<ReflectanceMbvh<FCPW_SIMD_WIDTH, 2,
                                    ReflectanceLineSegment<PrimitiveBound>,
                                    ReflectanceMbvhNode<2>, WideNodeBound>> mbvh;
#endif
    PolygonSoup<2> soup;
    std::vector<ReflectanceLineSegment<PrimitiveBound>> lineSegments;
    std::vector<ReflectanceLineSegment<PrimitiveBound> *> lineSegmentPtrs;
    std::vector<fcpw::SilhouettePrimitive<2> *> silhouettePtrsStub;
};

template <>
class FcpwRobinBoundaryHandler<3> {
public:
    // constructor
    FcpwRobinBoundaryHandler() {
        baseline = nullptr;
        bvh = nullptr;
#ifdef FCPW_USE_ENOKI
        mbvh = nullptr;
#endif
    }

    // builds an FCPW acceleration structure (specifically a bounding volume hierarchy) from
    // a set of positions, indices, and min and max absolute coefficient values per mesh face.
    // Uses a simple list of mesh faces for brute-force geometric queries when buildBvh is false.
    void buildAccelerationStructure(const std::vector<Vector3>& positions,
                                    const std::vector<Vector3i>& indices,
                                    std::function<bool(float, int)> ignoreCandidateSilhouette,
                                    const std::vector<float>& minRobinCoeffValues,
                                    const std::vector<float>& maxRobinCoeffValues,
                                    bool buildBvh=true,
                                    bool enableBvhVectorization=false,
                                    bool printStats=true) {
        if (positions.size() > 0) {
            struct EdgeFaceAdjacency {
                EdgeFaceAdjacency(): adjacentFaceIndices{-1, -1} {}
                int adjacentFaceIndices[2];
            };

            // set the vertex and triangle count
            int V = (int)positions.size();
            int T = (int)indices.size();
            if (minRobinCoeffValues.size() != T || maxRobinCoeffValues.size() != T) {
                std::cerr << "FcpwRobinBoundaryHandler<3>::buildAccelerationStructure: invalid Robin coefficient sizes!" << std::endl;
                exit(EXIT_FAILURE);
            }

            std::map<std::pair<int, int>, EdgeFaceAdjacency> edgeTable;
            soup.positions = positions;
            soup.indices.resize(3*T);
            triangles.resize(T);
            trianglePtrs.resize(T, nullptr);

            // update soup and triangle indices
            for (int i = 0; i < T; i++) {
                ReflectanceTriangle<PrimitiveBound>& triangle = triangles[i];
                trianglePtrs[i] = &triangle;
                triangle.soup = &soup;
                triangle.setIndex(i);
                triangle.minCoefficientValue = minRobinCoeffValues[i];
                triangle.maxCoefficientValue = maxRobinCoeffValues[i];

                for (int j = 0; j < 3; j++) {
                    int k = (j + 1)%3;
                    int I = (int)indices[i][j];
                    int J = (int)indices[i][k];
                    bool performedSwap = false;
                    if (I > J) {
                        std::swap(I, J);
                        performedSwap = true;
                    }

                    std::pair<int, int> vIndices(I, J);
                    if (edgeTable.find(vIndices) == edgeTable.end()) {
                        EdgeFaceAdjacency e;
                        e.adjacentFaceIndices[performedSwap ? 1 : 0] = i;
                        edgeTable[vIndices] = e;

                    } else {
                        EdgeFaceAdjacency& e = edgeTable[vIndices];
                        e.adjacentFaceIndices[performedSwap ? 1 : 0] = i;
                    }

                    soup.indices[3*i + j] = (int)indices[i][j];
                    triangle.indices[j] = (int)indices[i][j];
                }
            }

            // compute adjacent normals for triangle primitives
            for (int i = 0; i < T; i++) {
                ReflectanceTriangle<PrimitiveBound>& triangle = triangles[i];
                Vector3 n0 = triangle.normal(true);

                for (int j = 0; j < 3; j++) {
                    int k = (j + 1)%3;
                    int I = (int)indices[i][j];
                    int J = (int)indices[i][k];
                    bool performedSwap = false;
                    if (I > J) {
                        std::swap(I, J);
                        performedSwap = true;
                    }

                    std::pair<int, int> vIndices(I, J);
                    const EdgeFaceAdjacency& e = edgeTable[vIndices];
                    int adjacentFaceIndex = e.adjacentFaceIndices[performedSwap ? 0 : 1];

                    if (adjacentFaceIndex != -1) {
                        triangle.hasAdjacentFace[j] = true;
                        triangle.n[j] = triangles[adjacentFaceIndex].normal(true);

                    } else {
                        triangle.hasAdjacentFace[j] = false;
                    }

                    if (ignoreCandidateSilhouette && triangle.hasAdjacentFace[j]) {
                        const Vector3& pa = soup.positions[indices[i][j]];
                        const Vector3& pb = soup.positions[indices[i][k]];
                        const Vector3& nj = triangle.n[j];
                        Vector3 edgeDir = (pb - pa).normalized();

                        float dihedralAngle = std::atan2(edgeDir.dot(nj.cross(n0)), n0.dot(nj));
                        triangle.ignoreAdjacentFace[j] = ignoreCandidateSilhouette(dihedralAngle, triangle.getIndex());

                    } else {
                        triangle.ignoreAdjacentFace[j] = false;
                    }
                }
            }

            // build aggregate
            if (buildBvh) {
                if (enableBvhVectorization) {
#ifdef FCPW_USE_ENOKI
                    bvh = createReflectanceBvh<3, ReflectanceTriangle<PrimitiveBound>, NodeBound>(soup, trianglePtrs, silhouettePtrsStub,
                                                                                                  printStats, true, FCPW_SIMD_WIDTH);
                    mbvh = createVectorizedReflectanceBvh<3, ReflectanceTriangle<PrimitiveBound>, WideNodeBound, NodeBound>(
                                                                                                  bvh.get(), trianglePtrs,
                                                                                                  silhouettePtrsStub, printStats);
#else
                    bvh = createReflectanceBvh<3, ReflectanceTriangle<PrimitiveBound>, NodeBound>(soup, trianglePtrs, silhouettePtrsStub, printStats);
#endif
                } else {
                    bvh = createReflectanceBvh<3, ReflectanceTriangle<PrimitiveBound>, NodeBound>(soup, trianglePtrs, silhouettePtrsStub, printStats);
                }

            } else {
                baseline = createReflectanceBaseline<3, ReflectanceTriangle<PrimitiveBound>>(trianglePtrs, silhouettePtrsStub);
            }
        }
    }

    // updates the Robin coefficients on the boundary mesh
    void updateCoefficientValues(const std::vector<float>& minRobinCoeffValues,
                                 const std::vector<float>& maxRobinCoeffValues) {
        if (baseline) {
            baseline->updateCoefficientValues(minRobinCoeffValues, maxRobinCoeffValues);

#ifdef FCPW_USE_ENOKI
        } else if (mbvh) {
            mbvh->updateCoefficientValues(minRobinCoeffValues, maxRobinCoeffValues);
#endif
        } else if (bvh) {
            bvh->updateCoefficientValues(minRobinCoeffValues, maxRobinCoeffValues);
        }
    }

    // members
    typedef RobinTriangleBound PrimitiveBound;
    typedef RobinBvhNodeBound<3> NodeBound;
    std::unique_ptr<ReflectanceBaseline<3, ReflectanceTriangle<PrimitiveBound>>> baseline;
    std::unique_ptr<ReflectanceBvh<3, ReflectanceBvhNode<3>, ReflectanceTriangle<PrimitiveBound>, NodeBound>> bvh;
#ifdef FCPW_USE_ENOKI
    typedef RobinMbvhNodeBound<3> WideNodeBound;
    std::unique_ptr<ReflectanceMbvh<FCPW_SIMD_WIDTH, 3,
                                    ReflectanceTriangle<PrimitiveBound>,
                                    ReflectanceMbvhNode<3>, WideNodeBound>> mbvh;
#endif
    PolygonSoup<3> soup;
    std::vector<ReflectanceTriangle<PrimitiveBound>> triangles;
    std::vector<ReflectanceTriangle<PrimitiveBound> *> trianglePtrs;
    std::vector<fcpw::SilhouettePrimitive<3> *> silhouettePtrsStub;
};

inline std::function<bool(float, int)> getIgnoreCandidateSilhouetteCallback(bool solveDoubleSided,
                                                                            float silhouettePrecision) {
    return [solveDoubleSided, silhouettePrecision](float dihedralAngle, int index) -> bool {
        // ignore convex vertices/edges for closest silhouette point tests when solving an interior problem;
        // NOTE: for complex scenes with both open and closed meshes, the primitive index argument
        // (of an adjacent line segment/triangle in the scene) can be used to determine whether a
        // vertex/edge should be ignored as a candidate for silhouette tests.
        return solveDoubleSided ? false : dihedralAngle < silhouettePrecision;
    };
}

template <size_t DIM>
void populateSdfGrid(FcpwDirichletBoundaryHandler<DIM>& dirichletBoundaryHandler,
                     SdfGrid<DIM>& sdfGrid, const Vectori<DIM>& gridShape,
                     bool computeUnsignedDistance)
{
    fcpw::Aggregate<DIM> *absorbingBoundaryAggregate = dirichletBoundaryHandler.scene.getSceneData()->aggregate.get();
    if (absorbingBoundaryAggregate) {
        std::function<Array<float, 1>(const Vector<DIM>&)> sdfDataCallback = [absorbingBoundaryAggregate, computeUnsignedDistance](
                                                                             const Vector<DIM>& x) -> Array<float, 1> {
            Vector<DIM> queryPt = x;
            fcpw::Interaction<DIM> interaction;
            fcpw::BoundingSphere<DIM> sphere(queryPt, fcpw::maxFloat);
            absorbingBoundaryAggregate->findClosestPoint(sphere, interaction, !computeUnsignedDistance);

            float distance = computeUnsignedDistance ? interaction.d : interaction.signedDistance(queryPt);
            return Array<float, 1>(distance);
        };

        sdfGrid.set(sdfDataCallback, gridShape);
    }
}

// returns the direction with every -0 component replaced by +0, for the watertight ray queries:
// their set-up picks the near and far box planes per axis with the test d < 0, which is false
// for -0 while 1/-0 = -inf, so a direction with a -0 component (e.g. one exactly along a
// coordinate axis) can miss every primitive; relies on IEEE signed zeros (no fast-math)
template <size_t DIM>
inline Vector<DIM> withoutNegativeZeros(const Vector<DIM>& dir)
{
    Vector<DIM> d = dir;
    for (size_t i = 0; i < DIM; i++) {
        if (d(i) == 0.0f) d(i) = 0.0f;
    }

    return d;
}

template <size_t DIM>
void populateGeometricQueriesForDirichletBoundary(FcpwDirichletBoundaryHandler<DIM>& dirichletBoundaryHandler,
                                                  GeometricQueries<DIM>& geometricQueries)
{
    fcpw::Aggregate<DIM> *absorbingBoundaryAggregate = dirichletBoundaryHandler.scene.getSceneData()->aggregate.get();
    if (absorbingBoundaryAggregate) {
        geometricQueries.hasNonEmptyAbsorbingBoundary = true;
        geometricQueries.computeDistToAbsorbingBoundary = [absorbingBoundaryAggregate](
                                                          const Vector<DIM>& x, bool computeSignedDistance) -> float {
            Vector<DIM> queryPt = x;
            fcpw::Interaction<DIM> interaction;
            fcpw::BoundingSphere<DIM> sphere(queryPt, fcpw::maxFloat);
            absorbingBoundaryAggregate->findClosestPoint(sphere, interaction, computeSignedDistance);

            return computeSignedDistance ? interaction.signedDistance(queryPt) : interaction.d;
        };
        geometricQueries.projectToAbsorbingBoundary = [absorbingBoundaryAggregate](
                                                      Vector<DIM>& x, Vector<DIM>& normal,
                                                      float& distance, bool computeSignedDistance) -> bool {
            Vector<DIM> queryPt = x;
            fcpw::Interaction<DIM> interaction;
            fcpw::BoundingSphere<DIM> sphere(queryPt, fcpw::maxFloat);
            bool found = absorbingBoundaryAggregate->findClosestPoint(sphere, interaction, computeSignedDistance);
            if (!found) {
                normal = Vector<DIM>::Zero();
                distance = fcpw::maxFloat;
                return false;
            }

            x = interaction.p;
            normal = interaction.n;
            distance = computeSignedDistance ? interaction.signedDistance(queryPt) : interaction.d;

            return true;
        };
        geometricQueries.intersectAbsorbingBoundary = [&geometricQueries, absorbingBoundaryAggregate](
                                                      const Vector<DIM>& origin, const Vector<DIM>& normal,
                                                      const Vector<DIM>& dir, float tMax, bool onAbsorbingBoundary,
                                                      IntersectionPoint<DIM>& intersectionPt) -> bool {
            Vector<DIM> queryOrigin = onAbsorbingBoundary ?
                                      geometricQueries.offsetPointAlongDirection(origin, -normal) :
                                      origin;
            Vector<DIM> queryDir = dir;
            fcpw::Ray<DIM> queryRay(queryOrigin, queryDir, tMax);
            fcpw::Interaction<DIM> queryInteraction;
            bool hit;
            if (geometricQueries.robustRayQueries) {
                fcpw::Ray<DIM> robustRay(queryOrigin, withoutNegativeZeros<DIM>(queryDir), tMax);
                hit = absorbingBoundaryAggregate->intersectRobust(robustRay, queryInteraction);

            } else {
                hit = absorbingBoundaryAggregate->intersect(queryRay, queryInteraction, false);
            }
            if (!hit) return false;

            intersectionPt.pt = queryInteraction.p;
            intersectionPt.normal = queryInteraction.n;
            intersectionPt.dist = queryInteraction.d;

            return true;
        };
        geometricQueries.intersectAbsorbingBoundaryAllHits = [&geometricQueries, absorbingBoundaryAggregate](
                                                             const Vector<DIM>& origin, const Vector<DIM>& normal,
                                                             const Vector<DIM>& dir, float tMax, bool onAbsorbingBoundary,
                                                             std::vector<IntersectionPoint<DIM>>& intersectionPts) -> int {
            Vector<DIM> queryOrigin = onAbsorbingBoundary ?
                                      geometricQueries.offsetPointAlongDirection(origin, -normal) :
                                      origin;
            Vector<DIM> queryDir = dir;
            fcpw::Ray<DIM> queryRay(queryOrigin, queryDir, tMax);
            std::vector<fcpw::Interaction<DIM>> queryInteractions;
            int nIntersections = absorbingBoundaryAggregate->intersect(queryRay, queryInteractions, false, true);

            intersectionPts.clear();
            for (int i = 0; i < nIntersections; i++) {
                intersectionPts.emplace_back(IntersectionPoint<DIM>(queryInteractions[i].p,
                                                                    queryInteractions[i].n,
                                                                    queryInteractions[i].d));
            }

            return nIntersections;
        };
        geometricQueries.computeAbsorbingBoundarySignedVolume = [absorbingBoundaryAggregate]() -> float {
            return absorbingBoundaryAggregate->signedVolume();
        };
    }
}

// moves x to at least the given depth inside the reflecting boundary (see
// GeometricQueries::containOffsetPoints): up to 3 passes; each finds the nearest face within
// depth + 2u of the point and, if the point lies less than depth - 2u on the inner side of that
// face's plane (or on its outer side), moves it along the face's inward normal to depth + u;
// u is the float spacing at the point's largest coordinate, so rounding the moved point keeps it
// at least depth deep, and a point already deep enough (to within 2u) is left unchanged. With a
// polygon soup (triangles), the face's plane is computed in double precision from its vertices;
// without one, from the closest point and normal of the closest-point query.
template <size_t DIM, typename ReflectingBoundaryAggregateType>
Vector<DIM> pushInsideReflectingBoundaryImpl(const ReflectingBoundaryAggregateType *reflectingBoundaryAggregate,
                                             const fcpw::PolygonSoup<DIM> *soup,
                                             const Vector<DIM>& x, float depth)
{
    using VectorD = Eigen::Matrix<double, DIM, 1>;
    Vector<DIM> y = x;
    for (int pass = 0; pass < 3; pass++) {
        float m = y.cwiseAbs().maxCoeff();
        float u = std::nextafter(m, std::numeric_limits<float>::max()) - m;
        float r = depth + 2.0f*u;
        fcpw::BoundingSphere<DIM> sphere(y, r*r);
        fcpw::Interaction<DIM> interaction;
        if (!reflectingBoundaryAggregate->findClosestPoint(sphere, interaction, true)) break;

        VectorD planePt = interaction.p.template cast<double>();
        VectorD n = interaction.n.template cast<double>();
        if constexpr (DIM == 3) {
            if (soup) {
                int t = interaction.primitiveIndex;
                VectorD pa = soup->positions[soup->indices[3*t + 0]].template cast<double>();
                VectorD pb = soup->positions[soup->indices[3*t + 1]].template cast<double>();
                VectorD pc = soup->positions[soup->indices[3*t + 2]].template cast<double>();
                planePt = pa;
                n = (pb - pa).cross(pc - pa).normalized(); // as in fcpw::Triangle::normal
            }
        }

        VectorD yd = y.template cast<double>();
        double signedPlaneDist = (yd - planePt).dot(n);
        if (signedPlaneDist <= -(double(depth) - 2.0*double(u))) break;

        y = (yd - (signedPlaneDist + double(depth) + double(u))*n).template cast<float>();
    }

    return y;
}

template <size_t DIM, typename ReflectingBoundaryAggregateType>
void populateGeometricQueriesForReflectingBoundary(const ReflectingBoundaryAggregateType *reflectingBoundaryAggregate,
                                                   std::function<float(float)> branchTraversalWeight,
                                                   GeometricQueries<DIM>& geometricQueries)
{
    if (reflectingBoundaryAggregate) {
        geometricQueries.hasNonEmptyReflectingBoundary = true;
        geometricQueries.computeDistToReflectingBoundary = [reflectingBoundaryAggregate](
                                                           const Vector<DIM>& x, bool computeSignedDistance) -> float {
            Vector<DIM> queryPt = x;
            fcpw::Interaction<DIM> interaction;
            fcpw::BoundingSphere<DIM> sphere(queryPt, fcpw::maxFloat);
            reflectingBoundaryAggregate->findClosestPoint(sphere, interaction, computeSignedDistance);

            return computeSignedDistance ? interaction.signedDistance(queryPt) : interaction.d;
        };
        geometricQueries.projectToReflectingBoundary = [reflectingBoundaryAggregate](
                                                       Vector<DIM>& x, Vector<DIM>& normal,
                                                       float& distance, bool computeSignedDistance) -> bool {
            Vector<DIM> queryPt = x;
            fcpw::Interaction<DIM> interaction;
            fcpw::BoundingSphere<DIM> sphere(queryPt, fcpw::maxFloat);
            bool found = reflectingBoundaryAggregate->findClosestPoint(sphere, interaction, computeSignedDistance);
            if (!found) {
                normal = Vector<DIM>::Zero();
                distance = fcpw::maxFloat;
                return false;
            }

            x = interaction.p;
            normal = interaction.n;
            distance = computeSignedDistance ? interaction.signedDistance(queryPt) : interaction.d;

            return true;
        };
        geometricQueries.intersectReflectingBoundary = [&geometricQueries, reflectingBoundaryAggregate](
                                                       const Vector<DIM>& origin, const Vector<DIM>& normal,
                                                       const Vector<DIM>& dir, float tMax, bool onReflectingBoundary,
                                                       IntersectionPoint<DIM>& intersectionPt) -> bool {
            Vector<DIM> queryOrigin = onReflectingBoundary ?
                                      geometricQueries.offsetPointAlongDirection(origin, -normal) :
                                      origin;
            Vector<DIM> queryDir = dir;
            fcpw::Ray<DIM> queryRay(queryOrigin, queryDir, tMax);
            fcpw::Interaction<DIM> queryInteraction;
            bool hit;
            if (geometricQueries.robustRayQueries) {
                fcpw::Ray<DIM> robustRay(queryOrigin, withoutNegativeZeros<DIM>(queryDir), tMax);
                hit = reflectingBoundaryAggregate->intersectRobust(robustRay, queryInteraction);

            } else {
                hit = reflectingBoundaryAggregate->intersect(queryRay, queryInteraction, false);
            }
            if (!hit) return false;

            intersectionPt.pt = queryInteraction.p;
            intersectionPt.normal = queryInteraction.n;
            intersectionPt.dist = queryInteraction.d;

            return true;
        };
        geometricQueries.intersectReflectingBoundaryAllHits = [&geometricQueries, reflectingBoundaryAggregate](
                                                              const Vector<DIM>& origin, const Vector<DIM>& normal,
                                                              const Vector<DIM>& dir, float tMax, bool onReflectingBoundary,
                                                              std::vector<IntersectionPoint<DIM>>& intersectionPts) -> int {
            Vector<DIM> queryOrigin = onReflectingBoundary ?
                                      geometricQueries.offsetPointAlongDirection(origin, -normal) :
                                      origin;
            Vector<DIM> queryDir = dir;
            fcpw::Ray<DIM> queryRay(queryOrigin, queryDir, tMax);
            std::vector<fcpw::Interaction<DIM>> queryInteractions;
            int nIntersections = reflectingBoundaryAggregate->intersect(queryRay, queryInteractions, false, true);

            intersectionPts.clear();
            for (int i = 0; i < nIntersections; i++) {
                intersectionPts.emplace_back(IntersectionPoint<DIM>(queryInteractions[i].p,
                                                                    queryInteractions[i].n,
                                                                    queryInteractions[i].d));
            }

            return nIntersections;
        };
        geometricQueries.intersectsWithReflectingBoundary = [&geometricQueries, reflectingBoundaryAggregate](
                                                            const Vector<DIM>& xi, const Vector<DIM>& xj,
                                                            const Vector<DIM>& ni, const Vector<DIM>& nj,
                                                            bool offseti, bool offsetj) -> bool {
            // an end point that is not offset gets the containment check too (with the visibility
            // offset as depth) when it is enabled: a point lying on a face would otherwise see
            // the segment blocked by that face
            bool containEndPoints = geometricQueries.containOffsetPoints &&
                                    geometricQueries.visibilityOffset >= 0.0f;
            float depth = geometricQueries.visibilityOffset;
            Vector<DIM> pt1 = offseti ? geometricQueries.offsetPointForVisibility(xi, -ni) :
                              (containEndPoints ? geometricQueries.pushInsideReflectingBoundary(xi, depth) : xi);
            Vector<DIM> pt2 = offsetj ? geometricQueries.offsetPointForVisibility(xj, -nj) :
                              (containEndPoints ? geometricQueries.pushInsideReflectingBoundary(xj, depth) : xj);

            if (geometricQueries.robustRayQueries) {
                // watertight closest-hit query along the segment from pt1 to pt2: any hit
                // up to pt2 blocks the line of sight (same set-up as hasLineOfSight)
                Vector<DIM> direction = pt2 - pt1;
                float dNorm = direction.norm();
                direction /= dNorm;

                fcpw::Ray<DIM> queryRay(pt1, withoutNegativeZeros<DIM>(direction), dNorm);
                fcpw::Interaction<DIM> queryInteraction;
                return reflectingBoundaryAggregate->intersectRobust(queryRay, queryInteraction);
            }

            return !reflectingBoundaryAggregate->hasLineOfSight(pt1, pt2);
        };
        geometricQueries.pushInsideReflectingBoundary = [reflectingBoundaryAggregate](
                                                        const Vector<DIM>& x, float depth) -> Vector<DIM> {
            return pushInsideReflectingBoundaryImpl<DIM, ReflectingBoundaryAggregateType>(
                reflectingBoundaryAggregate, nullptr, x, depth);
        };
        geometricQueries.sampleReflectingBoundary = [reflectingBoundaryAggregate, branchTraversalWeight](
                                                    const Vector<DIM>& x, float radius, const Vector<DIM>& randNums,
                                                    BoundarySample<DIM>& boundarySample) -> bool {
            Vector<DIM> queryPt = x;
            fcpw::BoundingSphere<DIM> querySphere(queryPt, radius*radius);
            fcpw::Interaction<DIM> queryInteraction;
            int nHits = reflectingBoundaryAggregate->intersect(querySphere, queryInteraction,
                                                               randNums, branchTraversalWeight);
            if (nHits < 1) return false;

            boundarySample.pt = queryInteraction.p;
            boundarySample.normal = queryInteraction.n;
            boundarySample.pdf = queryInteraction.d;

            return true;
        };
        geometricQueries.computeReflectingBoundarySignedVolume = [reflectingBoundaryAggregate]() -> float {
            return reflectingBoundaryAggregate->signedVolume();
        };
    }
}

template <size_t DIM, typename NeumannBoundaryAggregateType>
void populateStarRadiusQueryForNeumannBoundary(const NeumannBoundaryAggregateType *reflectingBoundaryAggregate,
                                               GeometricQueries<DIM>& geometricQueries)
{
    if (reflectingBoundaryAggregate) {
        geometricQueries.computeStarRadiusForReflectingBoundary = [reflectingBoundaryAggregate](
                                                                  const Vector<DIM>& x, float minRadius, float maxRadius,
                                                                  float silhouettePrecision, bool flipNormalOrientation) -> float {
            if (minRadius > maxRadius) return maxRadius;
            Vector<DIM> queryPt = x;
            bool flipNormals = true; // FCPW's internal convention requires normals to be flipped
            if (flipNormalOrientation) flipNormals = !flipNormals;
            float squaredSphereRadius = maxRadius < fcpw::maxFloat ? maxRadius*maxRadius : fcpw::maxFloat;
            fcpw::Interaction<DIM> interaction;
            fcpw::BoundingSphere<DIM> querySphere(queryPt, squaredSphereRadius);
            bool found = reflectingBoundaryAggregate->findClosestSilhouettePoint(
                querySphere, interaction, flipNormals, minRadius*minRadius, silhouettePrecision);

            return found ? std::max(interaction.d, minRadius) : std::max(maxRadius, minRadius);
        };
    }
}

namespace polar_sampling_detail {

// 2D frame of a plane for the inside test: drop the axis where |n| is largest and keep
// the other two in cyclic order, so the 2D cross product equals that component of the
// 3D cross product; s is the sign of the dropped component (orientation of the plane)
struct PlaneFrame { int iu, iv; float s; };

inline PlaneFrame computePlaneFrame(const Vector3& n)
{
    int k = 0;
    if (std::fabs(n[1]) > std::fabs(n[k])) k = 1;
    if (std::fabs(n[2]) > std::fabs(n[k])) k = 2;
    return PlaneFrame{(k + 1)%3, (k + 2)%3, n[k] >= 0.0f ? 1.0f : -1.0f};
}

inline bool lexicographicallyLess(const Vector3& a, const Vector3& b)
{
    if (a[0] != b[0]) return a[0] < b[0];
    if (a[1] != b[1]) return a[1] < b[1];
    return a[2] < b[2];
}

// checks whether the in-plane offset o (relative to the plane point p) lies on the inner
// side of the triangle edge a -> b; the edge function is always evaluated with the edge
// in a fixed (lexicographic) direction, so two triangles sharing an edge get exactly
// opposite values, and a point exactly on the edge belongs to the triangle that runs
// along the edge in that fixed direction (half-open rule); the edge function is written
// as cross(c1 - c0, o) + cross(c0, c1) so a small offset o is never added to a large one
inline bool isOnInnerSideOfEdge(const Vector3& a, const Vector3& b, const Vector3& p,
                                const Vector3& o, const PlaneFrame& frame)
{
    bool fixedDirection = lexicographicallyLess(a, b);
    Vector3 c0 = (fixedDirection ? a : b) - p;
    Vector3 c1 = (fixedDirection ? b : a) - p;
    Vector3 e = c1 - c0;
    float value = (e[frame.iu]*o[frame.iv] - e[frame.iv]*o[frame.iu]) +
                  (c0[frame.iu]*c1[frame.iv] - c0[frame.iv]*c1[frame.iu]);
    if (value == 0.0f) return fixedDirection;

    return (fixedDirection ? frame.s : -frame.s)*value > 0.0f;
}

inline bool isInsideTriangle(const Vector3& pa, const Vector3& pb, const Vector3& pc,
                             const Vector3& p, const Vector3& o, const PlaneFrame& frame)
{
    return isOnInnerSideOfEdge(pa, pb, p, o, frame) &&
           isOnInnerSideOfEdge(pb, pc, p, o, frame) &&
           isOnInnerSideOfEdge(pc, pa, p, o, frame);
}

} // namespace polar_sampling_detail

// Mixture sampling of the reflecting boundary in 3D: a triangle overlapping the query ball
// is selected by the aggregate's own sampling (with probability P = pdf*area, since the
// aggregate samples the selected triangle uniformly by area). A coin then picks one of two
// ways to draw the point in that triangle:
//   uniform: the aggregate's own uniform-area point, density p_uniform = 1/area;
//   polar:   a point in the triangle's plane with density p_polar = 1/(2 pi (R - d) r)
//            per unit area, where r is the distance to the query point x and d the
//            distance from x to the plane (r uniform in [d, R], angle uniform), rejected
//            if outside the triangle; p_polar = 0 outside the ball.
// The returned pdf is P*(0.5 p_uniform + 0.5 p_polar), both evaluated at the returned
// point (balance heuristic). This is unbiased, keeps G/pdf bounded near x (polar part)
// and stays efficient when the ball covers many triangles (uniform part). The inside
// test of polar points works on the in-plane offset from the foot point of x, which
// keeps precision near x, with a half-open rule on edges.
template <typename RobinBoundaryAggregateType>
void populatePolarSamplerForReflectingBoundary(const RobinBoundaryAggregateType *reflectingBoundaryAggregate,
                                               const fcpw::PolygonSoup<3> *soup,
                                               std::function<float(float)> branchTraversalWeight,
                                               GeometricQueries<3>& geometricQueries)
{
    if (!reflectingBoundaryAggregate) return;

    geometricQueries.sampleReflectingBoundaryPolar = [reflectingBoundaryAggregate, soup, branchTraversalWeight](
                                                     const Vector3& x, float radius, const Vector3& randNums,
                                                     float u1, float u2, float u3,
                                                     BoundarySample<3>& boundarySample) -> bool {
        // select a triangle
        Vector3 queryPt = x;
        fcpw::BoundingSphere<3> querySphere(queryPt, radius*radius);
        fcpw::Interaction<3> queryInteraction;
        int nHits = reflectingBoundaryAggregate->intersect(querySphere, queryInteraction,
                                                           randNums, branchTraversalWeight);
        if (nHits < 1) return false;

        int t = queryInteraction.primitiveIndex;
        const Vector3& pa = soup->positions[soup->indices[3*t + 0]];
        const Vector3& pb = soup->positions[soup->indices[3*t + 1]];
        const Vector3& pc = soup->positions[soup->indices[3*t + 2]];
        Vector3 n = (pb - pa).cross(pc - pa); // as in fcpw::Triangle::samplePoint
        float doubleArea = n.norm();
        n /= doubleArea;
        float selectionPdf = queryInteraction.d*0.5f*doubleArea; // aggregate pdf = P*2/doubleArea

        float signedDist = n.dot(x - pa);
        float d = std::fabs(signedDist);
        if (d >= radius) return false; // no point of the triangle inside the ball

        if (u3 < 0.5f) {
            // polar sample in the triangle's plane
            Vector3 p = x - signedDist*n;
            float r = d + u1*(radius - d);
            float rho = std::sqrt(std::max(r*r - d*d, 0.0f));
            Vector3 e1 = (pb - pa).normalized();
            Vector3 e2 = n.cross(e1);
            float theta = 2.0f*float(M_PI)*u2;
            Vector3 o = rho*(std::cos(theta)*e1 + std::sin(theta)*e2);
            if (!polar_sampling_detail::isInsideTriangle(pa, pb, pc, p, o,
                                                         polar_sampling_detail::computePlaneFrame(n))) {
                return false;
            }

            boundarySample.pt = p + o;

        } else {
            // the aggregate's uniform-area sample
            boundarySample.pt = queryInteraction.p;
        }

        // mixture density at the returned point; at dist = 0 the pdf is infinite and
        // the sample contributes 0
        boundarySample.normal = n;
        float dist = (boundarySample.pt - x).norm();
        float uniformPdf = 2.0f/doubleArea;
        float polarPdf = dist < radius ? 1.0f/(2.0f*float(M_PI)*(radius - d)*dist) : 0.0f;
        boundarySample.pdf = selectionPdf*(0.5f*uniformPdf + 0.5f*polarPdf);

        return true;
    };
}

template <size_t DIM, typename RobinBoundaryAggregateType>
void populateStarRadiusQueryForRobinBoundary(const RobinBoundaryAggregateType *reflectingBoundaryAggregate,
                                             GeometricQueries<DIM>& geometricQueries)
{
    if (reflectingBoundaryAggregate) {
        geometricQueries.computeStarRadiusForReflectingBoundary = [reflectingBoundaryAggregate](
                                                                  const Vector<DIM>& x, float minRadius, float maxRadius,
                                                                  float silhouettePrecision, bool flipNormalOrientation) -> float {
            if (minRadius > maxRadius) return maxRadius;
            Vector<DIM> queryPt = x;
            bool flipNormals = true; // FCPW's internal convention requires normals to be flipped
            if (flipNormalOrientation) flipNormals = !flipNormals;
            float squaredSphereRadius = maxRadius < fcpw::maxFloat ? maxRadius*maxRadius : fcpw::maxFloat;
            fcpw::BoundingSphere<DIM> querySphere(queryPt, squaredSphereRadius);
            reflectingBoundaryAggregate->computeSquaredStarRadius(querySphere, flipNormals, silhouettePrecision);

            return std::max(std::sqrt(querySphere.r2), minRadius);
        };
    }
}

// replaces pushInsideReflectingBoundary with the version that takes each face's plane from the
// triangle's vertices in double precision (the soup's vertex indices are stored per triangle in
// the order the triangles were given, as used by populatePolarSamplerForReflectingBoundary)
template <typename RobinBoundaryAggregateType>
void populatePushInsideQueryForRobinTriangles(const RobinBoundaryAggregateType *reflectingBoundaryAggregate,
                                              const fcpw::PolygonSoup<3> *soup,
                                              GeometricQueries<3>& geometricQueries)
{
    if (!reflectingBoundaryAggregate) return;

    geometricQueries.pushInsideReflectingBoundary = [reflectingBoundaryAggregate, soup](
                                                    const Vector3& x, float depth) -> Vector3 {
        return pushInsideReflectingBoundaryImpl<3, RobinBoundaryAggregateType>(
            reflectingBoundaryAggregate, soup, x, depth);
    };
}

template <size_t DIM>
void populateGeometricQueriesForNeumannBoundary(FcpwNeumannBoundaryHandler<DIM>& neumannBoundaryHandler,
                                                std::function<float(float)> branchTraversalWeight,
                                                GeometricQueries<DIM>& geometricQueries)
{
    fcpw::Aggregate<DIM> *reflectingBoundaryAggregate =
        neumannBoundaryHandler.scene.getSceneData()->aggregate.get();
    populateGeometricQueriesForReflectingBoundary<DIM, fcpw::Aggregate<DIM>>(
        reflectingBoundaryAggregate, branchTraversalWeight, geometricQueries);
    populateStarRadiusQueryForNeumannBoundary<DIM, fcpw::Aggregate<DIM>>(
        reflectingBoundaryAggregate, geometricQueries);
}

template <size_t DIM>
void populateGeometricQueriesForRobinBoundary(FcpwRobinBoundaryHandler<DIM>& robinBoundaryHandler,
                                              std::function<float(float)> branchTraversalWeight,
                                              GeometricQueries<DIM>& geometricQueries)
{
    std::cerr << "populateGeometricQueriesForRobinBoundary: Unsupported dimension: " << DIM << std::endl;
    exit(EXIT_FAILURE);
}

template <>
inline void populateGeometricQueriesForRobinBoundary<2>(FcpwRobinBoundaryHandler<2>& robinBoundaryHandler,
                                                        std::function<float(float)> branchTraversalWeight,
                                                        GeometricQueries<2>& geometricQueries)
{
    using PrimitiveBound = FcpwRobinBoundaryHandler<2>::PrimitiveBound;
    if (robinBoundaryHandler.baseline) {
        using RobinAggregateType = ReflectanceBaseline<2, ReflectanceLineSegment<PrimitiveBound>>;
        RobinAggregateType *reflectingBoundaryAggregate = robinBoundaryHandler.baseline.get();
        populateGeometricQueriesForReflectingBoundary<2, RobinAggregateType>(
            reflectingBoundaryAggregate, branchTraversalWeight, geometricQueries);
        populateStarRadiusQueryForRobinBoundary<2, RobinAggregateType>(
            reflectingBoundaryAggregate, geometricQueries);

#ifdef FCPW_USE_ENOKI
    } else if (robinBoundaryHandler.mbvh) {
        using RobinAggregateType = ReflectanceMbvh<FCPW_SIMD_WIDTH, 2,
                                                   ReflectanceLineSegment<PrimitiveBound>,
                                                   ReflectanceMbvhNode<2>,
                                                   FcpwRobinBoundaryHandler<2>::WideNodeBound>;
        RobinAggregateType *reflectingBoundaryAggregate = robinBoundaryHandler.mbvh.get();
        populateGeometricQueriesForReflectingBoundary<2, RobinAggregateType>(
            reflectingBoundaryAggregate, branchTraversalWeight, geometricQueries);
        populateStarRadiusQueryForRobinBoundary<2, RobinAggregateType>(
            reflectingBoundaryAggregate, geometricQueries);
#endif
    } else if (robinBoundaryHandler.bvh) {
        using RobinAggregateType = ReflectanceBvh<2, ReflectanceBvhNode<2>,
                                                  ReflectanceLineSegment<PrimitiveBound>,
                                                  FcpwRobinBoundaryHandler<2>::NodeBound>;
        RobinAggregateType *reflectingBoundaryAggregate = robinBoundaryHandler.bvh.get();
        populateGeometricQueriesForReflectingBoundary<2, RobinAggregateType>(
            reflectingBoundaryAggregate, branchTraversalWeight, geometricQueries);
        populateStarRadiusQueryForRobinBoundary<2, RobinAggregateType>(
            reflectingBoundaryAggregate, geometricQueries);
    }
}

template <>
inline void populateGeometricQueriesForRobinBoundary<3>(FcpwRobinBoundaryHandler<3>& robinBoundaryHandler,
                                                        std::function<float(float)> branchTraversalWeight,
                                                        GeometricQueries<3>& geometricQueries)
{
    using PrimitiveBound = FcpwRobinBoundaryHandler<3>::PrimitiveBound;
    if (robinBoundaryHandler.baseline) {
        using RobinAggregateType = ReflectanceBaseline<3, ReflectanceTriangle<PrimitiveBound>>;
        RobinAggregateType *reflectingBoundaryAggregate = robinBoundaryHandler.baseline.get();
        populateGeometricQueriesForReflectingBoundary<3, RobinAggregateType>(
            reflectingBoundaryAggregate, branchTraversalWeight, geometricQueries);
        populateStarRadiusQueryForRobinBoundary<3, RobinAggregateType>(
            reflectingBoundaryAggregate, geometricQueries);
        populatePolarSamplerForReflectingBoundary<RobinAggregateType>(
            reflectingBoundaryAggregate, &robinBoundaryHandler.soup, branchTraversalWeight, geometricQueries);
        populatePushInsideQueryForRobinTriangles<RobinAggregateType>(
            reflectingBoundaryAggregate, &robinBoundaryHandler.soup, geometricQueries);

#ifdef FCPW_USE_ENOKI
    } else if (robinBoundaryHandler.mbvh) {
        using RobinAggregateType = ReflectanceMbvh<FCPW_SIMD_WIDTH, 3,
                                                   ReflectanceTriangle<PrimitiveBound>,
                                                   ReflectanceMbvhNode<3>,
                                                   FcpwRobinBoundaryHandler<3>::WideNodeBound>;
        RobinAggregateType *reflectingBoundaryAggregate = robinBoundaryHandler.mbvh.get();
        populateGeometricQueriesForReflectingBoundary<3, RobinAggregateType>(
            reflectingBoundaryAggregate, branchTraversalWeight, geometricQueries);
        populateStarRadiusQueryForRobinBoundary<3, RobinAggregateType>(
            reflectingBoundaryAggregate, geometricQueries);
        populatePolarSamplerForReflectingBoundary<RobinAggregateType>(
            reflectingBoundaryAggregate, &robinBoundaryHandler.soup, branchTraversalWeight, geometricQueries);
        populatePushInsideQueryForRobinTriangles<RobinAggregateType>(
            reflectingBoundaryAggregate, &robinBoundaryHandler.soup, geometricQueries);
#endif
    } else if (robinBoundaryHandler.bvh) {
        using RobinAggregateType = ReflectanceBvh<3, ReflectanceBvhNode<3>,
                                                  ReflectanceTriangle<PrimitiveBound>,
                                                  FcpwRobinBoundaryHandler<3>::NodeBound>;
        RobinAggregateType *reflectingBoundaryAggregate = robinBoundaryHandler.bvh.get();
        populateGeometricQueriesForReflectingBoundary<3, RobinAggregateType>(
            reflectingBoundaryAggregate, branchTraversalWeight, geometricQueries);
        populateStarRadiusQueryForRobinBoundary<3, RobinAggregateType>(
            reflectingBoundaryAggregate, geometricQueries);
        populatePolarSamplerForReflectingBoundary<RobinAggregateType>(
            reflectingBoundaryAggregate, &robinBoundaryHandler.soup, branchTraversalWeight, geometricQueries);
        populatePushInsideQueryForRobinTriangles<RobinAggregateType>(
            reflectingBoundaryAggregate, &robinBoundaryHandler.soup, geometricQueries);
    }
}

inline std::function<float(float)> getBranchTraversalWeightCallback(float minRadialDist)
{
    HarmonicGreensFnFreeSpace<3> harmonicGreensFn;
    return [harmonicGreensFn, minRadialDist](float r2) -> float {
        float r = std::max(std::sqrt(r2), minRadialDist);
        return std::fabs(harmonicGreensFn.evaluate(r));
    };
}

template <size_t DIM, typename RobinAggregateType>
std::function<int(const Vector<DIM>&)> getClosestFaceIndexCallbackForAggregate(RobinAggregateType *robinBoundaryAggregate)
{
    return [robinBoundaryAggregate](const Vector<DIM>& x) -> int {
        fcpw::Interaction<DIM> interaction;
        fcpw::BoundingSphere<DIM> sphere(x, fcpw::maxFloat);
        bool found = robinBoundaryAggregate->findClosestPoint(sphere, interaction, false);

        return found ? interaction.primitiveIndex : -1;
    };
}

template <size_t DIM>
std::function<int(const Vector<DIM>&)> getClosestRobinBoundaryFaceIndexCallback(FcpwRobinBoundaryHandler<DIM>& robinBoundaryHandler,
                                                                              const std::string& caller)
{
    // NOTE: checks the aggregates in the same order as populateGeometricQueriesForRobinBoundary
    if (robinBoundaryHandler.baseline) {
        return getClosestFaceIndexCallbackForAggregate<DIM>(robinBoundaryHandler.baseline.get());

#ifdef FCPW_USE_ENOKI
    } else if (robinBoundaryHandler.mbvh) {
        return getClosestFaceIndexCallbackForAggregate<DIM>(robinBoundaryHandler.mbvh.get());
#endif
    } else if (robinBoundaryHandler.bvh) {
        return getClosestFaceIndexCallbackForAggregate<DIM>(robinBoundaryHandler.bvh.get());
    }

    throw std::invalid_argument(caller + ": the Robin boundary handler has no acceleration structure; "
                                "call buildAccelerationStructure first");
}

template <typename T, size_t DIM>
std::function<T(const Vector<DIM>&, const Vector<DIM>&, bool)> getPerFaceCallbackForRobinBoundary(
    FcpwRobinBoundaryHandler<DIM>& robinBoundaryHandler, const std::vector<T>& values, const std::string& caller)
{
    // the soup stores DIM vertex indices per face
    size_t nFaces = robinBoundaryHandler.soup.indices.size()/DIM;
    if (values.size() != nFaces) {
        throw std::invalid_argument(caller + ": expected one value per boundary face (" + std::to_string(nFaces) +
                                    "), got " + std::to_string(values.size()));
    }

    std::function<int(const Vector<DIM>&)> closestFaceIndex =
        getClosestRobinBoundaryFaceIndexCallback<DIM>(robinBoundaryHandler, caller);

    return [closestFaceIndex, values](const Vector<DIM>& x, const Vector<DIM>& n,
                                      bool returnBoundaryNormalAlignedValue) -> T {
        int faceIndex = closestFaceIndex(x);
        return faceIndex >= 0 ? values[faceIndex] : T(0.0f);
    };
}

template <typename T, size_t DIM>
std::function<T(const Vector<DIM>&, const Vector<DIM>&, bool)> getPerFaceRobinCallback(
    FcpwRobinBoundaryHandler<DIM>& robinBoundaryHandler, const std::vector<T>& values)
{
    return getPerFaceCallbackForRobinBoundary<T, DIM>(robinBoundaryHandler, values, "getPerFaceRobinCallback");
}

template <size_t DIM>
std::function<float(const Vector<DIM>&, const Vector<DIM>&, bool)> getPerFaceRobinCoefficientCallback(
    FcpwRobinBoundaryHandler<DIM>& robinBoundaryHandler, const std::vector<float>& values)
{
    return getPerFaceCallbackForRobinBoundary<float, DIM>(robinBoundaryHandler, values, "getPerFaceRobinCoefficientCallback");
}

} // zombie
