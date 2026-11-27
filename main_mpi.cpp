#include <mpi.h>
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int M = 1024, N = 1024;
    try {
        if (argc > 1) M = stoi(argv[1]);
        if (argc > 2) N = stoi(argv[2]);
    } catch (const exception&) {
        if (rank == 0) cerr << "Usage: main_mpi [M>=2] [N>=2]\n";
        MPI_Finalize();
        return 2;
    }
    if (M < 2 || N < 2 || size > M - 1 ||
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

    // Each rank owns consecutive rows, numbered as in the global grid.
    const int rows = Nx / size + (rank < Nx % size);
    const int first = 1 + rank * (Nx / size) + min(rank, Nx % size);
    const int last = first + (rows - 1);
    const int localSize = rows * Ny;

    auto idx = [first, Ny](int i, int j) { return (i - first) * Ny + (j - 1); };
    auto X   = [A1, h1](int i) { return A1 + i * h1; };
    auto Y   = [A2, h2](int j) { return A2 + j * h2; };

    vector<double> Q(localSize), F(localSize), B(localSize);

    const int K = 100; // accurancy
    for (int i = first; i <= last; ++i) {
        for (int j = 1; j <= N - 1; ++j) {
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
    for (int i = first; i <= last; ++i) {
        for (int j = 1; j <= N - 1; ++j) {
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

    vector<double> haloTop(Ny), haloBottom(Ny);
    auto applyA = [&](const vector<double>& u, vector<double>& out) {
        MPI_Request requests[4];
        int requestCount = 0;
        if (rank > 0) {
            MPI_Irecv(haloTop.data(), Ny, MPI_DOUBLE, rank - 1, 11, MPI_COMM_WORLD, &requests[requestCount++]);
            MPI_Isend(u.data(), Ny, MPI_DOUBLE, rank - 1, 12, MPI_COMM_WORLD, &requests[requestCount++]);
        }
        if (rank + 1 < size) {
            MPI_Irecv(haloBottom.data(), Ny, MPI_DOUBLE, rank + 1, 12, MPI_COMM_WORLD, &requests[requestCount++]);
            MPI_Isend(&u[idx(last, 1)], Ny, MPI_DOUBLE, rank + 1, 11, MPI_COMM_WORLD, &requests[requestCount++]);
        }
        MPI_Waitall(requestCount, requests, MPI_STATUSES_IGNORE);

        for (int i = first; i <= last; ++i) {
            for (int j = 1; j <= N - 1; ++j) {
                const int k = idx(i, j);
                double val = (2.0 * inv_h1_2 + 2.0 * inv_h2_2 + Q[k]) * u[k];

                if (i > 1) {
                    const double above = (i == first) ? haloTop[j - 1] : u[idx(i - 1, j)];
                    val -= above * inv_h1_2;
                }
                if (i < M - 1) {
                    const double below = (i == last) ? haloBottom[j - 1] : u[idx(i + 1, j)];
                    val -= below * inv_h1_2;
                }
                if (j > 1)     val -= u[idx(i, j - 1)] * inv_h2_2;
                if (j < N - 1) val -= u[idx(i, j + 1)] * inv_h2_2;

                out[k] = val;
            }
        }
    };

    auto dot = [&](const vector<double>& a, const vector<double>& b) {
        double s = 0.0;
        for (int k = 0; k < localSize; ++k) s += a[k] * b[k];
        double globalSum;
        MPI_Allreduce(&s, &globalSum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return globalSum;
    };

    auto applyPreconditioner = [&]() {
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

        for (int k = 0; k < localSize; ++k) {
            p[k] = z[k] + beta * p[k];
        }
        rz = rzNew;
    }

    double elapsed = MPI_Wtime() - t0;
    double time = 0.0;
    MPI_Reduce(&elapsed, &time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    applyA(w, Ap);
    for (int k = 0; k < localSize; ++k) r[k] = B[k] - Ap[k];

    const double res = sqrt(cellArea * dot(r, r));
    double localMax = 0.0, maxw = 0.0;
    for (double val : w) localMax = max(localMax, fabs(val));
    MPI_Reduce(&localMax, &maxw, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    vector<int> counts, displs;
    vector<double> solution;
    if (rank == 0) {
        counts.resize(size);
        displs.resize(size);
        solution.resize(n);
        for (int q = 0; q < size; ++q) {
            counts[q] = (Nx / size + (q < Nx % size)) * Ny;
            displs[q] = (q * (Nx / size) + min(q, Nx % size)) * Ny;
        }
    }
    MPI_Gatherv(w.data(), localSize, MPI_DOUBLE, solution.data(), counts.data(),
                displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        cout << "Variant 7: |x|+|y|<2, y<1\n";
        cout << "M=" << M << " N=" << N << "\n";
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

        std::ofstream fout("solution.csv");
        for (int i = 1; i <= M - 1; ++i)
            for (int j = 1; j <= N - 1; ++j)
                fout << X(i) << " " << Y(j) << " " << solution[(i - 1) * Ny + (j - 1)] << "\n";
    }

    MPI_Finalize();
    return converged ? 0 : 1;
}
