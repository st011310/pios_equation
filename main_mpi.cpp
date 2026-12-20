#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
using namespace std;

struct Point { double x, y; };

// v7: |x| + |y| < 2, y < 1
const vector<Point> domain_polygon = {
    {-2.0,  0.0},
    { 0.0, -2.0},
    { 2.0,  0.0},
    { 1.0,  1.0},
    {-1.0,  1.0}
};

double f(double x, double y)   { return 1.0; }
double phi(double x, double y) { return sin(x + y); }
double v0(double x, double y)  { return sin(x + y); }

bool insideDomain(double x, double y) {
    bool inside = false;
    const int n = (int)domain_polygon.size();
    for (int i = 0, j = n - 1; i < n; j = i++) {
        const Point& pi = domain_polygon[i];
        const Point& pj = domain_polygon[j];
        // y between pi.y and pj.y
        const bool isCorrectY = (pi.y > y) != (pj.y > y);
        if (!isCorrectY) continue;
        // y - pi.y = delta y / delta x + (x - pi.x)
        const auto xOfY = (pj.x - pi.x) * (y - pi.y) / (pj.y - pi.y) + pi.x;
        if (x < xOfY) inside = !inside;
    }
    return inside;
}

// Split intervals evenly. Adjacent closed domains share their interface nodes.
struct Range {
    int first, last;  // owned interior nodes (inclusive)
    int count() const { return last - first + 1; }
};

Range ownedRange(int intervals, int parts, int coordinate) {
    int width = intervals / parts;
    int extra = intervals % parts;
    int begin = coordinate * width + min(coordinate, extra);
    int end = begin + width + (coordinate < extra);
    return {begin + 1, min(end, intervals - 1)};
}

int main(int argc, char** argv) {
#ifdef _OPENMP
    // MPI calls are made by the initial thread, outside OpenMP regions.
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#else
    MPI_Init(&argc, &argv);
#endif
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

#ifdef _OPENMP
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) cerr << "MPI_THREAD_FUNNELED is required\n";
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
    omp_set_dynamic(0);
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    int minThreads, maxThreads;
    MPI_Allreduce(&threads, &minThreads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&threads, &maxThreads, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (minThreads != maxThreads) {
        if (rank == 0) cerr << "Inconsistent OpenMP team sizes across MPI processes\n";
        MPI_Finalize();
        return 2;
    }
#endif

    int M = 1024, N = 1024;
    try {
        if (argc > 1) M = stoi(argv[1]);
        if (argc > 2) N = stoi(argv[2]);
    } catch (const exception&) {
        if (rank == 0) cerr << "Usage: " << argv[0] << " [M>=2] [N>=2]\n";
        MPI_Finalize();
        return 2;
    }
    if (M < 2 || N < 2 ||
        (M - 1) > numeric_limits<int>::max() / (N - 1)) {
        if (rank == 0) cerr << "Invalid grid size or too many MPI processes\n";
        MPI_Finalize();
        return 2;
    }

    double A1 =  1e100, B1 = -1e100;
    double A2 =  1e100, B2 = -1e100;
    const double pad = 0.25;
    for (const auto& p : domain_polygon) {
        A1 = min(A1, p.x - pad); B1 = max(B1, p.x + pad);
        A2 = min(A2, p.y - pad); B2 = max(B2, p.y + pad);
    }

    const double h1 = (B1 - A1) / M;
    const double h2 = (B2 - A2) / N;
    const double h  = max(h1, h2);
    const double eps = h * h;
    const double inv_h1_2 = 1.0 / (h1 * h1);
    const double inv_h2_2 = 1.0 / (h2 * h2);

    const int Nx = M - 1;
    const int Ny = N - 1;
    const int n  = Nx * Ny;

    int px = 0, py = 0;
    double bestRatio = numeric_limits<double>::infinity();
    for (int x = 1; x <= min(size, Nx); ++x) {
        if (size % x != 0) continue;
        int y = size / x;
        if (y > Ny || ownedRange(M, x, x - 1).count() < 1 ||
                      ownedRange(N, y, y - 1).count() < 1) continue;
        // A closed domain with k intervals has k+1 nodes on this axis.
        double minX = M / x + 1.0, maxX = minX + (M % x != 0);
        double minY = N / y + 1.0, maxY = minY + (N % y != 0);
        double ratio = max(maxX / minY, maxY / minX);
        if (ratio <= 2.0 && ratio < bestRatio) {
            px = x;
            py = y;
            bestRatio = ratio;
        }
    }
    if (px == 0) {
        if (rank == 0) cerr << "No balanced rectangular process grid for these dimensions\n";
        MPI_Finalize();
        return 2;
    }
    const int rx = rank / py, ry = rank % py;
    const Range ix = ownedRange(M, px, rx), iy = ownedRange(N, py, ry);
    const int rows = ix.count(), cols = iy.count();
    const int localSize = rows * cols;
    auto idx = [&](int i, int j) { return (i - ix.first) * cols + (j - iy.first); };
    auto X   = [A1, h1](int i) { return A1 + i * h1; };
    auto Y   = [A2, h2](int j) { return A2 + j * h2; };

    vector<double> Q(localSize), F(localSize), B(localSize);

    const int K = 100;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = ix.first; i <= ix.last; ++i) {
        for (int j = iy.first; j <= iy.last; ++j) {
            const double xl = A1 + (i - 0.5) * h1;
            const double yl = A2 + (j - 0.5) * h2;

            int cnt = 0;
            double fsum = 0.0;
            for (int a = 0; a < K; ++a) {
                for (int b = 0; b < K; ++b) {
                    const double x = xl + (a + 0.5) * h1 / K;
                    const double y = yl + (b + 0.5) * h2 / K;
                    if (insideDomain(x, y)) {
                        ++cnt;
                        fsum += f(x, y);
                    }
                }
            }

            const double frac = double(cnt) / double(K * K);
            const int k = idx(i, j);
            Q[k] = (1.0 - frac) / (eps * eps);
            F[k] = fsum / double(K * K);
        }
    }

    // Правая часть B = F + Q*v0 + вклад граничных узлов
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = ix.first; i <= ix.last; ++i) {
        for (int j = iy.first; j <= iy.last; ++j) {
            const int k = idx(i, j);
            double rhs = F[k] + Q[k] * v0(X(i), Y(j));

            if (i == 1)     rhs += v0(X(0), Y(j)) * inv_h1_2;
            if (i == M - 1) rhs += v0(X(M), Y(j)) * inv_h1_2;
            if (j == 1)     rhs += v0(X(i), Y(0)) * inv_h2_2;
            if (j == N - 1) rhs += v0(X(i), Y(N)) * inv_h2_2;

            B[k] = rhs;
        }
    }

    vector<double> w(localSize, 0.0), r = B, z(localSize), p(localSize), Ap(localSize);

    const int top = rx > 0 ? rank - py : MPI_PROC_NULL;
    const int bottom = rx + 1 < px ? rank + py : MPI_PROC_NULL;
    const int left = ry > 0 ? rank - 1 : MPI_PROC_NULL;
    const int right = ry + 1 < py ? rank + 1 : MPI_PROC_NULL;
    vector<double> haloTop(cols), haloBottom(cols), haloLeft(rows), haloRight(rows);
    vector<double> sendLeft(rows), sendRight(rows);
    auto applyA = [&](const vector<double>& u, vector<double>& out) {
        for (int i = ix.first; i <= ix.last; ++i) {
            sendLeft[i - ix.first] = u[idx(i, iy.first)];
            sendRight[i - ix.first] = u[idx(i, iy.last)];
        }
        MPI_Sendrecv(u.data(), cols, MPI_DOUBLE, top, 0,
                     haloBottom.data(), cols, MPI_DOUBLE, bottom, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&u[idx(ix.last, iy.first)], cols, MPI_DOUBLE, bottom, 1,
                     haloTop.data(), cols, MPI_DOUBLE, top, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(sendLeft.data(), rows, MPI_DOUBLE, left, 2,
                     haloRight.data(), rows, MPI_DOUBLE, right, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(sendRight.data(), rows, MPI_DOUBLE, right, 3,
                     haloLeft.data(), rows, MPI_DOUBLE, left, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        #pragma omp parallel for schedule(static)
        for (int i = ix.first; i <= ix.last; ++i) {
            for (int j = iy.first; j <= iy.last; ++j) {
                const int k = idx(i, j);
                double val = (2.0 * inv_h1_2 + 2.0 * inv_h2_2 + Q[k]) * u[k];

                if (i > 1) {
                    const double above = (i == ix.first) ? haloTop[j - iy.first] : u[idx(i - 1, j)];
                    val -= above * inv_h1_2;
                }
                if (i < M - 1) {
                    const double below = (i == ix.last) ? haloBottom[j - iy.first] : u[idx(i + 1, j)];
                    val -= below * inv_h1_2;
                }
                if (j > 1) {
                    const double prev = (j == iy.first) ? haloLeft[i - ix.first] : u[idx(i, j - 1)];
                    val -= prev * inv_h2_2;
                }
                if (j < N - 1) {
                    const double next = (j == iy.last) ? haloRight[i - ix.first] : u[idx(i, j + 1)];
                    val -= next * inv_h2_2;
                }

                out[k] = val;
            }
        }
    };

    auto dot = [&](const vector<double>& a, const vector<double>& b) {
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) schedule(static)
        for (int k = 0; k < localSize; ++k) s += a[k] * b[k];
        double globalSum;
        MPI_Allreduce(&s, &globalSum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return globalSum;
    };

    auto applyPreconditioner = [&]() {
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < localSize; ++k) {
            const double D = 2.0 * inv_h1_2 + 2.0 * inv_h2_2 + Q[k];
            z[k] = r[k] / D;
        }
    };

    // Evaluate J(w) directly instead of deriving it from the recursively updated residual.
    auto functionalAndScale = [&](const vector<double>& u) {
        applyA(u, Ap);
        double sumAu = 0.0;
        double sumBu = 0.0;
        double absSum = 0.0;
        #pragma omp parallel for reduction(+:sumAu,sumBu,absSum) schedule(static)
        for (int k = 0; k < localSize; ++k) {
            const double au = Ap[k] * u[k];
            const double bu = B[k] * u[k];
            sumAu += au;
            sumBu += bu;
            absSum += 0.5 * abs(au) + abs(bu);
        }
        const double local[3] = {sumAu, sumBu, absSum};
        double sums[3];
        MPI_Allreduce(local, sums, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const double cellArea = h1 * h2;
        return pair<double, double>{
            cellArea * (0.5 * sums[0] - sums[1]),
            cellArea * sums[2]
        };
    };

    applyPreconditioner();
    p = z;
    double rz = dot(z, r);

    const double delta = 1e-8;
    const int maxIter = n;
    const double cellArea = h1 * h2;
    // Allow for accumulation error in the parallel reductions.
    const double roundoffFactor =
        8.0 * (n + 1.0) * numeric_limits<double>::epsilon();
    vector<double> lastMonotoneW = w;
    double lastJ = 0.0;
    double lastJScale = 0.0;
    double stepNorm = 0.0;
    int restarts = 0;
    int iterations = 0;
    bool converged = false;
    bool breakdown = false;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    while (iterations < maxIter && !converged && !breakdown) {
        ++iterations;
        if (!(rz > 0.0) || !isfinite(rz)) {
            breakdown = true;
            break;
        }

        applyA(p, Ap);
        const double denom = dot(Ap, p);
        if (!(denom > 0.0) || !isfinite(denom)) {
            breakdown = true;
            break;
        }

        const double alpha = rz / denom;
        if (!isfinite(alpha)) {
            breakdown = true;
            break;
        }

        #pragma omp parallel for schedule(static)
        for (int k = 0; k < localSize; ++k) {
            w[k] += alpha * p[k];
            r[k] -= alpha * Ap[k];
        }

        stepNorm = abs(alpha) * sqrt(cellArea * dot(p, p));

        const pair<double, double> functionalResult = functionalAndScale(w);
        const double candidateJ = functionalResult.first;
        const double candidateJScale = functionalResult.second;
        if (!isfinite(stepNorm) || !isfinite(candidateJ) ||
            !isfinite(candidateJScale)) {
            w = lastMonotoneW;
            breakdown = true;
            break;
        }
        const double jTolerance = roundoffFactor *
            max({lastJScale, candidateJScale, abs(lastJ), abs(candidateJ)});
        if (candidateJ > lastJ + jTolerance) {
            w = lastMonotoneW;
            applyA(w, Ap);
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < localSize; ++k) r[k] = B[k] - Ap[k];
            applyPreconditioner();
            p = z;
            rz = dot(z, r);
            stepNorm = 0.0;
            ++restarts;
            continue;
        }

        lastJ = candidateJ;
        lastJScale = candidateJScale;
        lastMonotoneW = w;
        if (stepNorm < delta) {
            converged = true;
            break;
        }

        applyPreconditioner();
        const double rzNew = dot(z, r);
        if (!(rzNew > 0.0) || !isfinite(rzNew)) {
            breakdown = true;
            break;
        }
        const double beta = rzNew / rz;

        #pragma omp parallel for schedule(static)
        for (int k = 0; k < localSize; ++k) {
            p[k] = z[k] + beta * p[k];
        }
        rz = rzNew;
    }

    double elapsed = MPI_Wtime() - t0;
    double time = 0.0;
    MPI_Reduce(&elapsed, &time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    applyA(w, Ap);
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < localSize; ++k) r[k] = B[k] - Ap[k];

    const double res = sqrt(cellArea * dot(r, r));
    double localMax = 0.0, maxw = 0.0;
    #pragma omp parallel for reduction(max:localMax) schedule(static)
    for (int k = 0; k < localSize; ++k) localMax = max(localMax, fabs(w[k]));
    MPI_Reduce(&localMax, &maxw, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    vector<int> counts, displs;
    vector<double> packed;
    if (rank == 0) {
        counts.resize(size);
        displs.resize(size);
        packed.resize(n);
        int offset = 0;
        for (int q = 0; q < size; ++q) {
            counts[q] = ownedRange(M, px, q / py).count() * ownedRange(N, py, q % py).count();
            displs[q] = offset;
            offset += counts[q];
        }
    }
    MPI_Gatherv(w.data(), localSize, MPI_DOUBLE, packed.data(), counts.data(),
                displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int outputOk = 1;
    if (rank == 0) {
        cout << "Variant 7: |x|+|y|<2, y<1\n";
        cout << "M=" << M << " N=" << N << "\n";
#ifdef _OPENMP
        cout << "mpi_processes=" << size << " omp_threads=" << threads << "\n";
#endif
        cout << "process_grid=" << px << "x" << py << "\n";
        cout << "h1=" << h1 << " h2=" << h2 << " eps=" << eps << "\n";
        cout << "iterations=" << iterations << "\n";
        cout << "time=" << time << " sec\n";
        cout << "||r||_E=" << res << "\n";
        cout << "step_norm_E=" << stepNorm << " delta=" << delta << "\n";
        cout << "J=" << lastJ << " J_restarts=" << restarts << "\n";
        cout << "converged=" << (converged ? "yes" : "no") << "\n";
        cout << "max|w|=" << maxw << "\n";
        if (breakdown) {
            cerr << "CG breakdown after " << iterations << " iteration(s)\n";
        } else if (!converged) {
            cerr << "CG did not converge within " << maxIter << " iteration(s)\n";
        }

        vector<double> solution(n);
        for (int q = 0; q < size; ++q) {
            Range x = ownedRange(M, px, q / py), y = ownedRange(N, py, q % py);
            int k = displs[q];
            for (int i = x.first; i <= x.last; ++i)
                for (int j = y.first; j <= y.last; ++j)
                    solution[(i - 1) * Ny + (j - 1)] = packed[k++];
        }
        std::ofstream fout("solution.csv");
        for (int i = 1; i <= M - 1; ++i)
            for (int j = 1; j <= N - 1; ++j)
                fout << X(i) << " " << Y(j) << " " << solution[(i - 1) * Ny + (j - 1)] << "\n";
        fout.close();
        if (!fout) {
            cerr << "Cannot write solution.csv\n";
            outputOk = 0;
        }
    }

    MPI_Bcast(&outputOk, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return converged && outputOk ? 0 : 1;
}
