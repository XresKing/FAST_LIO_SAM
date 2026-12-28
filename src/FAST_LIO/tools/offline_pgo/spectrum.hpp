#ifndef FAST_LIO_OFFLINE_SPECTRUM_HPP
#define FAST_LIO_OFFLINE_SPECTRUM_HPP
#include <Eigen/SparseCholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <cmath>
#include <stdexcept>

namespace offline_pgo
{
// Block inverse iteration with Rayleigh-Ritz; no extra dependency or dense NxN
// eigendecomposition. Caller checks residuals, PSD and the requested spectral gap.
inline void smallestModes(const Eigen::SparseMatrix<double>& h, int requested,
                          Eigen::VectorXd& values, Eigen::MatrixXd& vectors,
                          int& iterations)
{
    const int n = h.rows();
    if(h.cols() != n || requested <= 0 || requested >= n)
        throw std::runtime_error("Invalid spectrum dimensions");
    const int block = std::min(n, std::max(24, requested + 12));
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(h);
    if(solver.info() != Eigen::Success || solver.vectorD().minCoeff() <= 0)
        throw std::runtime_error("Conditional Hessian is not positive definite");
    Eigen::MatrixXd q(n, block);
    for(int i = 0; i < n; ++i)
        for(int j = 0; j < block; ++j)
            q(i,j) = std::sin((i+1)*(j+1)*0.731) + std::cos((i+1)*(j+2)*0.173);
    q = q.householderQr().householderQ() * Eigen::MatrixXd::Identity(n, block);
    for(iterations = 1; iterations <= 300; ++iterations)
    {
        Eigen::MatrixXd z = solver.solve(q);
        if(solver.info() != Eigen::Success || !z.allFinite())
            throw std::runtime_error("Inverse iteration solve failed");
        q = z.householderQr().householderQ() * Eigen::MatrixXd::Identity(n, block);
        const Eigen::MatrixXd hq = h*q;
        Eigen::MatrixXd reduced = q.transpose()*hq;
        reduced = (0.5*(reduced+reduced.transpose())).eval();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(reduced);
        if(eig.info() != Eigen::Success) throw std::runtime_error("Ritz eigensolve failed");
        q = (q*eig.eigenvectors()).eval();
        values = eig.eigenvalues().head(requested);
        vectors = q.leftCols(requested);
        double error = 0;
        for(int j = 0; j < requested; ++j)
            error = std::max(error, (h*vectors.col(j)-values(j)*vectors.col(j)).norm() /
                             std::max(std::abs(values(j)), 1e-12));
        if(error < 1e-6) return;
    }
    throw std::runtime_error("Weak spectrum did not converge in 300 iterations");
}
}
#endif