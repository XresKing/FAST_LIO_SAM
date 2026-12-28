#include "spectrum.hpp"
#include <gtest/gtest.h>

TEST(OfflineSpectrum, MatchesDenseCoupledChain)
{
    const int n=90;
    Eigen::MatrixXd h=Eigen::MatrixXd::Zero(n,n);
    for(int i=0;i<n;++i)
    {
        h(i,i)+=0.01;
        if(i){h(i,i)+=1;h(i-1,i-1)+=1;h(i,i-1)-=1;h(i-1,i)-=1;}
    }
    h(0,0)+=2;
    Eigen::SparseMatrix<double> sparse=h.sparseView();
    Eigen::VectorXd values;Eigen::MatrixXd vectors;int iterations;
    offline_pgo::smallestModes(sparse,6,values,vectors,iterations);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> dense(h);
    EXPECT_LT((values-dense.eigenvalues().head(6)).norm(),1e-9);
    EXPECT_LT((vectors.transpose()*vectors-Eigen::MatrixXd::Identity(6,6)).norm(),1e-10);
    for(int i=0;i<6;++i)
        EXPECT_LT((sparse*vectors.col(i)-values(i)*vectors.col(i)).norm()/values(i),1e-6);
}

TEST(OfflineSpectrum, RejectsUnfixedGaugeAndInvalidDimensions)
{
    Eigen::SparseMatrix<double> singular(30,30);
    singular.setZero();
    Eigen::VectorXd values;Eigen::MatrixXd vectors;int iterations;
    EXPECT_THROW(offline_pgo::smallestModes(singular,4,values,vectors,iterations),std::runtime_error);
    EXPECT_THROW(offline_pgo::smallestModes(singular,30,values,vectors,iterations),std::runtime_error);
}