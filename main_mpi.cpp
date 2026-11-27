#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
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
double f(double, double) { return 1.0; }
double phi(double x, double y) { return sin(x + y); }
double v0(double x, double y)  { return sin(x + y); }
bool insideDomain(double x, double y) {
    bool inside = false;
    for (int i=0, j=int(domain_polygon.size())-1; i<int(domain_polygon.size()); j=i++) {
        const auto &pi=domain_polygon[i], &pj=domain_polygon[j];
        if ((pi.y>y)!=(pj.y>y)) {
            const double xOfY=(pj.x-pi.x)*(y-pi.y)/(pj.y-pi.y)+pi.x;
            if (x<xOfY) inside=!inside;
        }
    }
    return inside;
}

int main(int argc, char** argv) {
    MPI_Init(&argc,&argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    int M=1024, N=1024;
    try {
        if (argc>1) M=stoi(argv[1]);
        if (argc>2) N=stoi(argv[2]);
    } catch (const exception&) {
        if (rank==0) cerr << "Usage: main_mpi [M>=2] [N>=2]\n";
        MPI_Finalize(); return 2;
    }
    if (M<2 || N<2 || size>M-1) {
        if (rank==0) cerr << "Require M,N>=2 and ranks<=M-1\n";
        MPI_Finalize(); return 2;
    }
    double A1=1e100,B1=-1e100,A2=1e100,B2=-1e100;
    const double pad=0.25;
    for (const auto& pt:domain_polygon) {
        A1=min(A1,pt.x-pad); B1=max(B1,pt.x+pad);
        A2=min(A2,pt.y-pad); B2=max(B2,pt.y+pad);
    }
    const double h1=(B1-A1)/M, h2=(B2-A2)/N;
    const double h=max(h1,h2), eps=h*h;
    const double inv_h1_2=1.0/(h1*h1), inv_h2_2=1.0/(h2*h2);
    const int Nx=M-1, Ny=N-1, n=Nx*Ny;
    const int rows=Nx/size+(rank<Nx%size);
    const int first=1+rank*(Nx/size)+min(rank,Nx%size);
    const int count=rows*Ny;
    auto X=[&](int i){return A1+i*h1;};
    auto Y=[&](int j){return A2+j*h2;};
    auto idx=[&](int localRow,int j){return localRow*Ny+(j-1);};
    vector<double> Q(count),F(count),B(count);
    const int K=100;
    for (int row=0; row<rows; ++row) {
        const int i=first+row;
        for (int j=1; j<=Ny; ++j) {
            const double xl=A1+(i-0.5)*h1, yl=A2+(j-0.5)*h2;
            int cnt=0; double fsum=0.0;
            for (int a=0;a<K;++a) for (int b=0;b<K;++b) {
                const double x=xl+(a+0.5)*h1/K;
                const double y=yl+(b+0.5)*h2/K;
                if (insideDomain(x,y)) { ++cnt; fsum+=f(x,y); }
            }
            const int k=idx(row,j);
            const double frac=double(cnt)/double(K*K);
            Q[k]=(1.0-frac)/(eps*eps);
            F[k]=fsum/double(K*K);
        }
    }
    for (int row=0;row<rows;++row) {
        const int i=first+row;
        for (int j=1;j<=Ny;++j) {
            const int k=idx(row,j);
            double rhs=F[k]+Q[k]*v0(X(i),Y(j));
            if (i==1) rhs+=v0(X(0),Y(j))*inv_h1_2;
            if (i==M-1) rhs+=v0(X(M),Y(j))*inv_h1_2;
            if (j==1) rhs+=v0(X(i),Y(0))*inv_h2_2;
            if (j==N-1) rhs+=v0(X(i),Y(N))*inv_h2_2;
            B[k]=rhs;
        }
    }
    vector<double> w(count,0.0),r=B,z(count),p(count),Ap(count),lastMonotoneW=w;
    vector<double> haloTop(Ny,0.0),haloBottom(Ny,0.0);
    auto applyA=[&](const vector<double>& u,vector<double>& out) {
        MPI_Request req[4]; int nr=0;
        if (rank>0) {
            MPI_Irecv(haloTop.data(),Ny,MPI_DOUBLE,rank-1,11,MPI_COMM_WORLD,&req[nr++]);
            MPI_Isend(u.data(),Ny,MPI_DOUBLE,rank-1,12,MPI_COMM_WORLD,&req[nr++]);
        }
        if (rank+1<size) {
            MPI_Irecv(haloBottom.data(),Ny,MPI_DOUBLE,rank+1,12,MPI_COMM_WORLD,&req[nr++]);
            MPI_Isend(u.data()+(rows-1)*Ny,Ny,MPI_DOUBLE,rank+1,11,MPI_COMM_WORLD,&req[nr++]);
        }
        if (nr) MPI_Waitall(nr,req,MPI_STATUSES_IGNORE);
        for (int row=0;row<rows;++row) {
            const int i=first+row;
            for (int j=1;j<=Ny;++j) {
                const int k=idx(row,j);
                double val=(2.0*inv_h1_2+2.0*inv_h2_2+Q[k])*u[k];
                if (i>1) val-=(row>0?u[idx(row-1,j)]:haloTop[j-1])*inv_h1_2;
                if (i<M-1) val-=(row+1<rows?u[idx(row+1,j)]:haloBottom[j-1])*inv_h1_2;
                if (j>1) val-=u[idx(row,j-1)]*inv_h2_2;
                if (j<N-1) val-=u[idx(row,j+1)]*inv_h2_2;
                out[k]=val;
            }
        }
    };
    auto dot=[&](const vector<double>& a,const vector<double>& b) {
        double local=0.0,global=0.0;
        for (int k=0;k<count;++k) local+=a[k]*b[k];
        MPI_Allreduce(&local,&global,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        return global;
    };
    auto applyPreconditioner=[&]() {
        for (int k=0;k<count;++k) {
            const double D=2.0*inv_h1_2+2.0*inv_h2_2+Q[k];
            z[k]=r[k]/D;
        }
    };
    const double cellArea=h1*h2;
    auto functionalAndScale=[&](const vector<double>& u) {
        applyA(u,Ap);
        double local[3]={0,0,0},global[3];
        for (int k=0;k<count;++k) {
            const double au=Ap[k]*u[k],bu=B[k]*u[k];
            local[0]+=au; local[1]+=bu;
            local[2]+=0.5*abs(au)+abs(bu);
        }
        MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        return pair<double,double>{cellArea*(0.5*global[0]-global[1]),cellArea*global[2]};
    };
    applyPreconditioner(); p=z;
    double rz=dot(z,r);
    const double delta=1e-8;
    const int maxIter=n;
    const double roundoffFactor=8.0*(n+1.0)*numeric_limits<double>::epsilon();
    double lastJ=0,lastJScale=0,stepNorm=0;
    int restarts=0,iterations=0;
    bool converged=false,breakdown=false;
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0=MPI_Wtime();
    while (iterations<maxIter && !converged && !breakdown) {
        ++iterations;
        if (!(rz>0.0)||!isfinite(rz)) {breakdown=true;break;}
        applyA(p,Ap);
        const double denom=dot(Ap,p);
        if (!(denom>0.0)||!isfinite(denom)) {breakdown=true;break;}
        const double alpha=rz/denom;
        if (!isfinite(alpha)) {breakdown=true;break;}
        for (int k=0;k<count;++k) {w[k]+=alpha*p[k];r[k]-=alpha*Ap[k];}
        stepNorm=abs(alpha)*sqrt(cellArea*dot(p,p));
        const auto result=functionalAndScale(w);
        const double candidateJ=result.first,candidateJScale=result.second;
        if (!isfinite(stepNorm)||!isfinite(candidateJ)||!isfinite(candidateJScale)) {
            w=lastMonotoneW;breakdown=true;break;
        }
        const double jTolerance=roundoffFactor*max({lastJScale,candidateJScale,abs(lastJ),abs(candidateJ)});
        if (candidateJ>lastJ+jTolerance) {
            w=lastMonotoneW;applyA(w,Ap);
            for (int k=0;k<count;++k) r[k]=B[k]-Ap[k];
            applyPreconditioner();p=z;rz=dot(z,r);
            stepNorm=0;++restarts;continue;
        }
        lastJ=candidateJ;lastJScale=candidateJScale;lastMonotoneW=w;
        if (stepNorm<delta) {converged=true;break;}
        applyPreconditioner();
        const double rzNew=dot(z,r);
        if (!(rzNew>0.0)||!isfinite(rzNew)) {breakdown=true;break;}
        const double beta=rzNew/rz;
        for (int k=0;k<count;++k) p[k]=z[k]+beta*p[k];
        rz=rzNew;
    }
    double elapsed=MPI_Wtime()-t0,time=0;
    MPI_Reduce(&elapsed,&time,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    applyA(w,Ap);
    for (int k=0;k<count;++k) r[k]=B[k]-Ap[k];
    const double res=sqrt(cellArea*dot(r,r));
    double localMax=0,maxw=0;
    for (double val:w) localMax=max(localMax,fabs(val));
    MPI_Reduce(&localMax,&maxw,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    vector<int> counts,displs;
    vector<double> solution;
    if (rank==0) {
        counts.resize(size);displs.resize(size);solution.resize(n);
        for (int q=0;q<size;++q) {
            counts[q]=(Nx/size+(q<Nx%size))*Ny;
            displs[q]=(q*(Nx/size)+min(q,Nx%size))*Ny;
        }
    }
    MPI_Gatherv(w.data(),count,MPI_DOUBLE,rank==0?solution.data():nullptr,
                rank==0?counts.data():nullptr,rank==0?displs.data():nullptr,
                MPI_DOUBLE,0,MPI_COMM_WORLD);
    if (rank==0) {
        cout << "Variant 7: |x|+|y|<2, y<1\n";
        cout << "M="<<M<<" N="<<N<<"\n";
        cout << "h1="<<h1<<" h2="<<h2<<" eps="<<eps<<"\n";
        cout << "iterations="<<iterations<<"\n";
        cout << "time="<<time<<" sec\n";
        cout << "||r||_E="<<res<<"\n";
        cout << "step_norm_E="<<stepNorm<<" delta="<<delta<<"\n";
        cout << "J="<<lastJ<<" J_restarts="<<restarts<<"\n";
        cout << "converged="<<(converged?"yes":"no")<<"\n";
        cout << "max|w|="<<maxw<<"\n";
        if (breakdown) cerr<<"CG breakdown after "<<iterations<<" iteration(s)\n";
        else if (!converged) cerr<<"CG did not converge within "<<maxIter<<" iteration(s)\n";
        ofstream fout("solution.csv");
        for (int i=1;i<=M-1;++i) for (int j=1;j<=N-1;++j)
            fout<<X(i)<<" "<<Y(j)<<" "<<solution[(i-1)*Ny+(j-1)]<<"\n";
    }
    MPI_Finalize();
    return converged?0:1;
}
