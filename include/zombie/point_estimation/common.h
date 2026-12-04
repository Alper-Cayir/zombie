// This file provides various convenience structs and enums to specify settings
// and extract outputs from the algorithms implemented in Zombie. Specifically, in
// addition to the PDE and GeometricQueries interfaces, the user should populate, via
// their constructors, the WalkSettings and SamplePoint structs for the walk-on-spheres
// and walk-on-stars algorithms. For each SamplePoint where the PDE is to be solved,
// the SampleStatistics struct can be used to query the estimated solution, gradient,
// and other statistics.

#pragma once

#include <zombie/core/pde.h>
#include <zombie/core/geometric_queries.h>
#include <zombie/core/distributions.h>
#include <atomic>
#include <memory>

#define ZOMBIE_RADIUS_SHRINK_PERCENTAGE 0.99f

namespace zombie {

// A flag that asks a running solve to stop early. Attach it to WalkSettings::stopFlag
// before the solve; requestStop() may then be called from any thread at any time. Walk
// on stars checks the flag before each walk (a walk already running, including all of
// its split branches, is completed), so after a request each point stops within one
// walk; the statistics of every point that skipped requested walks are marked with
// SampleStatistics::wasStopped(). Solvers built on walk on stars that keep their own
// results (e.g. boundary value caching) stop with it too, but do not pass the mark on, so
// their results after a stop must be discarded by the caller (check isStopRequested()).
// reset() clears the request; call it only while no
// solve is using the flag (a reset during a solve lets the remaining walks run, while
// points that already stopped stay short and marked).
class StopFlag {
public:
    StopFlag(): stopRequested(false) {}
    StopFlag(const StopFlag&) = delete;
    StopFlag& operator=(const StopFlag&) = delete;

    // asks every solve using this flag to stop before its next walk
    void requestStop() { stopRequested.store(true); }

    // clears the request
    void reset() { stopRequested.store(false); }

    // returns true once a stop has been requested (and not reset since)
    bool isStopRequested() const { return stopRequested.load(); }

private:
    std::atomic<bool> stopRequested;
};

struct WalkSettings {
    // constructors
    WalkSettings(float epsilonShellForAbsorbingBoundary_,
                 float epsilonShellForReflectingBoundary_,
                 int maxWalkLength_,
                 bool solveDoubleSided_):
                 epsilonShellForAbsorbingBoundary(epsilonShellForAbsorbingBoundary_),
                 epsilonShellForReflectingBoundary(epsilonShellForReflectingBoundary_),
                 silhouettePrecision(1e-3f),
                 russianRouletteThreshold(0.0f),
                 splittingThreshold(std::numeric_limits<float>::max()),
                 maxWalkLength(maxWalkLength_),
                 stepsBeforeApplyingTikhonov(0),
                 stepsBeforeUsingMaximalSpheres(maxWalkLength_),
                 solveDoubleSided(solveDoubleSided_),
                 useGradientControlVariates(true),
                 useGradientAntitheticVariates(true),
                 useCosineSamplingForDerivatives(false),
                 ignoreAbsorbingBoundaryContribution(false),
                 ignoreReflectingBoundaryContribution(false),
                 ignoreSourceContribution(false),
                 printLogs(false),
                 rClamp(1e-4f),
                 polarBoundarySampling(false),
                 containWalkPoints(false),
                 stopFlag(nullptr) {}
    WalkSettings(float epsilonShellForAbsorbingBoundary_,
                 float epsilonShellForReflectingBoundary_,
                 float silhouettePrecision_,
                 float russianRouletteThreshold_,
                 float splittingThreshold_,
                 int maxWalkLength_,
                 int stepsBeforeApplyingTikhonov_,
                 int stepsBeforeUsingMaximalSpheres_,
                 bool solveDoubleSided_,
                 bool useGradientControlVariates_,
                 bool useGradientAntitheticVariates_,
                 bool useCosineSamplingForDerivatives_,
                 bool ignoreAbsorbingBoundaryContribution_,
                 bool ignoreReflectingBoundaryContribution_,
                 bool ignoreSourceContribution_,
                 bool printLogs_):
                 epsilonShellForAbsorbingBoundary(epsilonShellForAbsorbingBoundary_),
                 epsilonShellForReflectingBoundary(epsilonShellForReflectingBoundary_),
                 silhouettePrecision(silhouettePrecision_),
                 russianRouletteThreshold(russianRouletteThreshold_),
                 splittingThreshold(splittingThreshold_),
                 maxWalkLength(maxWalkLength_),
                 stepsBeforeApplyingTikhonov(stepsBeforeApplyingTikhonov_),
                 stepsBeforeUsingMaximalSpheres(stepsBeforeUsingMaximalSpheres_),
                 solveDoubleSided(solveDoubleSided_),
                 useGradientControlVariates(useGradientControlVariates_),
                 useGradientAntitheticVariates(useGradientAntitheticVariates_),
                 useCosineSamplingForDerivatives(useCosineSamplingForDerivatives_),
                 ignoreAbsorbingBoundaryContribution(ignoreAbsorbingBoundaryContribution_),
                 ignoreReflectingBoundaryContribution(ignoreReflectingBoundaryContribution_),
                 ignoreSourceContribution(ignoreSourceContribution_),
                 printLogs(printLogs_),
                 rClamp(1e-4f),
                 polarBoundarySampling(false),
                 containWalkPoints(false),
                 stopFlag(nullptr) {}

    // members
    float epsilonShellForAbsorbingBoundary;
    float epsilonShellForReflectingBoundary;
    float silhouettePrecision;
    float russianRouletteThreshold;
    float splittingThreshold;
    int maxWalkLength;
    int stepsBeforeApplyingTikhonov;
    int stepsBeforeUsingMaximalSpheres;
    bool solveDoubleSided; // NOTE: this flag should be set to true if the domain is not watertight
    bool useGradientControlVariates;
    bool useGradientAntitheticVariates;
    bool useCosineSamplingForDerivatives;
    bool ignoreAbsorbingBoundaryContribution;
    bool ignoreReflectingBoundaryContribution;
    bool ignoreSourceContribution;
    bool printLogs;
    // smallest distance at which the Green's function is evaluated for boundary
    // samples in walk on stars, i.e., G is evaluated at max(rClamp, distance);
    // the clamp bounds the variance of the estimator, but it also removes part of
    // the boundary contribution from samples closer than rClamp, so a smaller
    // value reduces that bias near reflecting boundaries
    float rClamp;
    // when true, walk on stars samples the reflecting boundary inside the star from an
    // equal mixture of uniform-area sampling and sampling with density proportional to
    // 1/r around the walk location (polar sampling in the plane of the selected
    // triangle), weighted by the mixture density, so that G/pdf stays bounded near the
    // walk without losing efficiency when the star covers many triangles; uses three
    // extra random numbers per boundary sample, and falls back to the uniform sampler
    // when the geometric queries do not provide it (currently provided for 3D FCPW
    // Robin boundaries)
    bool polarBoundarySampling;
    // when true, and only when the geometric queries use a fixed departure offset
    // (GeometricQueries::departureOffset >= 0), walk on stars moves the walk location after
    // each step that does not hit the reflecting boundary with the queries'
    // pushInsideReflectingBoundary, using the departure offset as depth: a location closer
    // than that to a reflecting face, or on its outer side (e.g. where the end point of a step
    // that just reaches a face is rounded onto or past it), is moved that deep inside; uses no
    // random numbers; same single-sided assumption as GeometricQueries::containOffsetPoints;
    // applied in walk on stars only (not in the reverse walk); false (the default) keeps the
    // original walk
    bool containWalkPoints;
    // optional stop flag (see StopFlag), checked by walk on stars before each walk;
    // nullptr (the default) or a flag that is never set leaves every walk unchanged;
    // not checked by walk on spheres or the reverse walk on stars; boundary value caching
    // stops with it (through walk on stars) but does not report the stop; the pointer itself
    // must not be reassigned while a solve is using these settings
    std::shared_ptr<StopFlag> stopFlag;
};

template <typename T, size_t DIM>
struct WalkState {
    // constructors
    WalkState(): totalReflectingBoundaryContribution(0.0f),
                 totalSourceContribution(0.0f),
                 currentPt(Vector<DIM>::Zero()),
                 currentNormal(Vector<DIM>::Zero()),
                 prevDirection(Vector<DIM>::Zero()),
                 prevDistance(0.0f), throughput(1.0f),
                 walkLength(0), onReflectingBoundary(false) {}
    WalkState(const Vector<DIM>& currentPt_,
              const Vector<DIM>& currentNormal_,
              const Vector<DIM>& prevDirection_,
              float prevDistance_,
              float throughput_,
              int walkLength_,
              bool onReflectingBoundary_):
              totalReflectingBoundaryContribution(0.0f),
              totalSourceContribution(0.0f),
              currentPt(currentPt_),
              currentNormal(currentNormal_),
              prevDirection(prevDirection_),
              prevDistance(prevDistance_),
              throughput(throughput_),
              walkLength(walkLength_),
              onReflectingBoundary(onReflectingBoundary_) {}

    // members
    T totalReflectingBoundaryContribution;
    T totalSourceContribution;
    Vector<DIM> currentPt;
    Vector<DIM> currentNormal;
    Vector<DIM> prevDirection;
    float prevDistance;
    float throughput;
    int walkLength;
    bool onReflectingBoundary;
};

enum class WalkCompletionCode {
    ReachedAbsorbingBoundary,
    TerminatedWithRussianRoulette,
    ExceededMaxWalkLength,
    EscapedDomain
};

enum class SampleType {
    InDomain, // applies to both interior and exterior sample points for watertight domains
    OnAbsorbingBoundary,
    OnReflectingBoundary
};

enum class EstimationQuantity {
    Solution,
    SolutionAndGradient,
    Skip
};

template <typename T, size_t DIM>
struct SamplePoint {
    // constructor
    SamplePoint(const Vector<DIM>& pt_,
                const Vector<DIM>& normal_,
                SampleType type_,
                EstimationQuantity estimationQuantity_,
                float pdf_,
                float distToAbsorbingBoundary_,
                float distToReflectingBoundary_):
                pt(pt_), normal(normal_), type(type_),
                estimationQuantity(estimationQuantity_), pdf(pdf_),
                distToAbsorbingBoundary(distToAbsorbingBoundary_),
                distToReflectingBoundary(distToReflectingBoundary_),
                estimateBoundaryNormalAligned(false),
                hasFixedSeed(false), fixedSeed(0), fixedStream(1) {
        directionForDerivative = Vector<DIM>::Zero();
        directionForDerivative(0) = 1.0f;
        reset();
    }

    // fixes the seed and stream of the random number generator, so that solving
    // with the same seed and stream always reproduces the same random walks;
    // distinct streams give distinct sequences for the same seed (e.g., one stream
    // per sample point); by default (i.e., if this function is never called) the
    // generator is seeded from the system clock
    void setSeed(uint64_t seed, uint64_t stream=1) {
        hasFixedSeed = true;
        fixedSeed = seed;
        fixedStream = stream;
        rng = pcg32(fixedSeed, fixedStream);
    }

    // resets solution data
    void reset() {
        rng = hasFixedSeed ? pcg32(fixedSeed, fixedStream) : seedRng();
        firstSphereRadius = 0.0f;
        robinCoeff = 0.0f;
        solution = T(0.0f);
        normalDerivative = T(0.0f);
        contribution = T(0.0f);
    }

    // members
    pcg32 rng;
    Vector<DIM> pt;
    Vector<DIM> normal;
    Vector<DIM> directionForDerivative;          // needed only for computing directional derivatives
    SampleType type;
    EstimationQuantity estimationQuantity;
    float pdf;
    float distToAbsorbingBoundary;
    float distToReflectingBoundary;
    float firstSphereRadius;                     // populated by WoSt
    float robinCoeff;                            // not populated by WoSt, but available for downstream use (e.g. BVC, RWS)
    T solution, normalDerivative, contribution;  // not populated by WoSt, but available for downstream use (e.g. BVC, RWS)
    bool estimateBoundaryNormalAligned;
    bool hasFixedSeed;                           // set by setSeed
    uint64_t fixedSeed;                          // set by setSeed
    uint64_t fixedStream;                        // set by setSeed
};

// NOTE: For data with multiple channels (e.g., 2D or 3D positions, rgb etc.),
// use Eigen::Array<float, CHANNELS, 1> (in place of Eigen::Matrix<float, CHANNELS, 1>)
// as it supports component wise operations
template <typename T, size_t DIM>
class SampleStatistics {
public:
    // constructor
    SampleStatistics() {
        reset();
    }

    // resets statistics
    void reset() {
        solutionMean = T(0.0f);
        solutionM2 = T(0.0f);
        for (int i = 0; i < DIM; i++) {
            gradientMean[i] = T(0.0f);
            gradientM2[i] = T(0.0f);
        }
        totalFirstSourceContribution = T(0.0f);
        totalDerivativeContribution = T(0.0f);
        nSolutionEstimates = 0;
        nGradientEstimates = 0;
        totalWalkLength = 0;
        totalSplits = 0;
        nCappedWalks = 0;
        stopped = false;
    }

    // adds solution estimate to running sum
    void addSolutionEstimate(const T& estimate) {
        nSolutionEstimates += 1;
        update(estimate, solutionMean, solutionM2, nSolutionEstimates);
    }

    // adds gradient estimate to running sum
    void addGradientEstimate(const T *boundaryEstimate, const T *sourceEstimate) {
        nGradientEstimates += 1;
        for (int i = 0; i < DIM; i++) {
            update(boundaryEstimate[i] + sourceEstimate[i], gradientMean[i],
                   gradientM2[i], nGradientEstimates);
        }
    }

    // adds gradient estimate to running sum
    void addGradientEstimate(const T *estimate) {
        nGradientEstimates += 1;
        for (int i = 0; i < DIM; i++) {
            update(estimate[i], gradientMean[i], gradientM2[i], nGradientEstimates);
        }
    }

    // adds source contribution for the first step to running sum
    void addFirstSourceContribution(const T& contribution) {
        totalFirstSourceContribution += contribution;
    }

    // adds derivative contribution to running sum
    void addDerivativeContribution(const T& contribution) {
        totalDerivativeContribution += contribution;
    }

    // adds walk length to running sum
    void addWalkLength(int length) {
        totalWalkLength += length;
    }

    // adds walk length to running sum
	void addSplits(int nSplits) {
		totalSplits += nSplits;
	}

    // counts a walk (a branch, when walks are split) that ended because it reached the maximum
    // walk length; such walks are still counted in the estimate, with their terminal contribution
    void addCappedWalk() {
        nCappedWalks += 1;
    }

    // marks these statistics as stopped: a stop request (WalkSettings::stopFlag) ended a
    // solve before all of its requested walks were run
    void markStopped() {
        stopped = true;
    }

    // merges two statistics
    void merge(const SampleStatistics<T, DIM>& other) {
        if (other.nSolutionEstimates > 0) {
            int N1 = nSolutionEstimates;
            int N2 = other.nSolutionEstimates;
            int N = N1 + N2;

            if (N1 == 0) {
                solutionMean = other.solutionMean;
                solutionM2 = other.solutionM2;

            } else {
                float fN1 = N1, fN2 = N2, fN = N;
                T delta = other.solutionMean - solutionMean;
                solutionMean = solutionMean + delta*(fN2/fN);
                solutionM2 = solutionM2 + other.solutionM2 + delta*delta*(fN1*fN2/fN);
            }
            nSolutionEstimates = N;
        }

        if (other.nGradientEstimates > 0) {
            int N1 = nGradientEstimates;
            int N2 = other.nGradientEstimates;
            int N = N1 + N2;
            float fN1 = N1, fN2 = N2, fN = N;
            for (int i = 0; i < DIM; i++) {
                if (N1 == 0) {
                    gradientMean[i] = other.gradientMean[i];
                    gradientM2[i] = other.gradientM2[i];

                } else {
                    T delta = other.gradientMean[i] - gradientMean[i];
                    gradientMean[i] = gradientMean[i] + delta*(fN2/fN);
                    gradientM2[i] = gradientM2[i] + other.gradientM2[i] + delta*delta*(fN1*fN2/fN);
                }
            }
            nGradientEstimates = N;
        }

        totalFirstSourceContribution = totalFirstSourceContribution + other.totalFirstSourceContribution;
        totalDerivativeContribution = totalDerivativeContribution + other.totalDerivativeContribution;
        totalWalkLength += other.totalWalkLength;
        totalSplits += other.totalSplits;
        nCappedWalks += other.nCappedWalks;
        stopped = stopped || other.stopped;
    }

    // returns estimated solution
    T getEstimatedSolution() const {
        return solutionMean;
    }

    // returns variance of estimated solution
    T getEstimatedSolutionVariance() const {
        int N = std::max(1, nSolutionEstimates - 1);
        return solutionM2/N;
    }

    // returns estimated gradient
    const T* getEstimatedGradient() const {
        return gradientMean;
    }

    // returns estimated gradient for specified channel
    T getEstimatedGradient(int channel) const {
        return gradientMean[channel];
    }

    // returns variance of estimated gradient
    std::vector<T> getEstimatedGradientVariance() const {
        int N = std::max(1, nGradientEstimates - 1);
        std::vector<T> variance(DIM);

        for (int i = 0; i < DIM; i++) {
            variance[i] = gradientM2[i]/N;
        }

        return variance;
    }

    // returns mean source contribution for the first step
    T getMeanFirstSourceContribution() const {
        int N = std::max(1, nSolutionEstimates);
        return totalFirstSourceContribution/N;
    }

    // returns estimated derivative
    T getEstimatedDerivative() const {
        int N = std::max(1, nSolutionEstimates);
        return totalDerivativeContribution/N;
    }

    // returns number of solution estimates
    int getSolutionEstimateCount() const {
        return nSolutionEstimates;
    }

    // returns number of gradient estimates
    int getGradientEstimateCount() const {
        return nGradientEstimates;
    }

    // returns mean walk length
    float getMeanWalkLength() const {
        int N = std::max(1, nSolutionEstimates);
        return (float)totalWalkLength/N;
    }

    // returns mean splits performed per walk
	float getMeanSplits() const {
        int N = std::max(1, nSolutionEstimates);
		return (float)totalSplits/N;
	}

    // returns the number of walks (branches, when walks are split) that ended because they
    // reached the maximum walk length
    int getCappedWalkCount() const {
        return nCappedWalks;
    }

    // returns true if a stop request ended any solve into these statistics (since the
    // last reset) before all of its requested walks were run; the estimate then rests on
    // fewer walks than requested
    bool wasStopped() const {
        return stopped;
    }

protected:
    // updates statistics
    void update(const T& estimate, T& mean, T& M2, int N) {
        T delta = estimate - mean;
        mean += delta/N;
        T delta2 = estimate - mean;
        M2 += delta*delta2;
    }

    // members
    T solutionMean, solutionM2;
    T gradientMean[DIM], gradientM2[DIM];
    T totalFirstSourceContribution;
    T totalDerivativeContribution;
    int nSolutionEstimates, nGradientEstimates;
    int totalWalkLength, totalSplits;
    int nCappedWalks;
    bool stopped;
};

} // zombie
