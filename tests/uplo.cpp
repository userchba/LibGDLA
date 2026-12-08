#include <gdla/pgemm.hpp>
#include "backend_args.hpp"

#include <cmath>
#include <complex>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace gdla;
using Z = std::complex<double>;
using M = Matrix<Z>;

bool present(int seed, int block_row, int block_col) {
    return (2*block_row + 3*block_col + seed) % 7 != 0;
}
Z sample(int seed, int i, int j) {
    return {((19*i+11*j+seed)%23-11)/8., ((5*i+17*j+3*seed)%19-9)/8.};
}
int block(const Axis& axis, int scalar) {
    int i=0;
    while (scalar >= axis.offset(i+1)) ++i;
    return i;
}
Z input(const M& a, int seed, int r, int c, char op) {
    if (op!='N') std::swap(r,c);
    if (!present(seed,block(a.rows(),r),block(a.cols(),c))) return {};
    const auto value = sample(seed,r,c);
    return op=='C' ? std::conj(value) : value;
}

void fill(M& matrix, int seed, bool poison_selected, Uplo uplo, bool poison_opposite) {
    for (int i=0; i<matrix.rows().blocks(); ++i)
        for (int j=0; j<matrix.cols().blocks(); ++j) {
            if (!matrix.stored_side(i,j) || matrix.owner(i,j)!=matrix.grid().rank() ||
                !present(seed,i,j)) continue;
            auto tile = make_tile<Z>(matrix.physical_rows(i),matrix.physical_cols(j));
            for (int x=0; x<matrix.rows().width(i); ++x)
                for (int y=0; y<matrix.cols().width(j); ++y) {
                    const int r=matrix.rows().offset(i)+x, c=matrix.cols().offset(j)+y;
                    const bool selected = uplo==Uplo::Upper ? r<=c : r>=c;
                    tile(x,y) = (selected && poison_selected) || (!selected && poison_opposite) ?
                        Z(std::numeric_limits<double>::quiet_NaN(),-0.0) : sample(seed,r,c);
                }
            matrix.set_tile(i,j,tile);
        }
}

void run(const Grid& g, Format fa, Format fb, Format fc, Structure structure,
         Uplo uplo, const Axis& rows, const Axis& k, const Axis& cols, char oa,
         char ob, Z alpha, Z beta, bool implicit) {
    M a(g,fa,oa=='N'?rows:k,oa=='N'?k:rows);
    M b(g,fb,ob=='N'?k:cols,ob=='N'?cols:k);
    M c(g,fc,rows,cols,structure,uplo);
    fill(a,2,false,uplo,false);
    fill(b,4,false,uplo,false);
    fill(c,7,beta==Z{},uplo,structure==Structure::General);
    M old=c;
    if (implicit) pgemm(oa,ob,alpha,a,b,beta,c);
    else pgemmt(uplo,oa,ob,alpha,a,b,beta,c);
    auto chosen = [&](int r,int s){return uplo==Uplo::Upper?r<=s:r>=s;};
    auto selected_value = [&](int r,int s) {
        Z z{};
        for (int q=0; q<k.size(); ++q) z+=input(a,2,r,q,oa)*input(b,4,q,s,ob);
        auto previous = present(7,block(rows,r),block(cols,s)) ? sample(7,r,s) : Z{};
        if (structure==Structure::Hermitian && r==s) previous.imag(0.);
        return alpha*z + beta*previous;
    };
    for (int i=0; i<rows.blocks(); ++i)
        for (int j=0; j<cols.blocks(); ++j) {
            if (c.owner(i,j)!=g.rank()) continue;
            if (!c.stored_side(i,j)) {
                if (c.has_local(i,j)) throw std::runtime_error("Unselected tile was allocated");
                continue;
            }
            auto output=c.local_tile(i,j), original=old.local_tile(i,j);
            for (int x=0; x<rows.width(i); ++x)
                for (int y=0; y<cols.width(j); ++y) {
                    const int r=rows.offset(i)+x, s=cols.offset(j)+y;
                    const Z got=output.empty()?Z{}:output(x,y);
                    if (!chosen(r,s) && structure==Structure::General) {
                        const Z ref=original.empty()?Z{}:original(x,y);
                        if (std::memcmp(&got,&ref,sizeof(Z)))
                            throw std::runtime_error("Opposite general triangle changed");
                        continue;
                    }
                    Z expected = chosen(r,s) ? selected_value(r,s) :
                                 structure==Structure::Triangular ? Z{} : std::conj(selected_value(s,r));
                    if (structure==Structure::Hermitian && r==s) expected.imag(0.);
                    if (!(std::abs(got-expected)<1e-11)) {
                        std::cerr<<"formats "<<int(fa)<<int(fb)<<int(fc)<<", structure "<<int(structure)
                                 <<", entry "<<r<<","<<s<<" got "<<got<<" expected "<<expected<<"\n";
                        throw std::runtime_error("Selected triangle failed scalar reference");
                    }
                }
            if (!output.empty()) {
                for (std::size_t x=0; x<output.shape[0]; ++x)
                    for (std::size_t y=0; y<output.shape[1]; ++y)
                        if ((x>=std::size_t(rows.width(i)) || y>=std::size_t(cols.width(j))) &&
                            output(x,y)!=Z{}) throw std::runtime_error("Boundary padding changed");
            }
        }
    if (structure!=Structure::General) {
        const auto opposite=uplo==Uplo::Upper?Uplo::Lower:Uplo::Upper;
        bool rejected=false;
        try { pgemmt(opposite,oa,ob,alpha,a,b,beta,c); }
        catch(const std::invalid_argument&) {rejected=true;}
        if (!rejected) throw std::runtime_error("Mismatching stored triangle was accepted");
    }
}
} // namespace

int main(int argc,char** argv) {
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    try {
        const auto config = gdla::test::backend_args(argc, argv);
        int size;
        MPI_Comm_size(MPI_COMM_WORLD,&size);
        int dims[2]={0,0};
        MPI_Dims_create(size,2,dims);
        ddla::DdlaHandle_t handle=nullptr;
        ddla::DDLA_CHECK(ddla::ddlaInit(handle, config.backend));
        if (config.communication)
            ddla::DDLA_CHECK(ddla::ddlaSetCommunication(handle, *config.communication));
        ddla::DDLA_CHECK(ddla::ddlaSet(handle,MPI_COMM_WORLD,dims[0],dims[1],'C'));
        {
            gdla::Grid g(handle);
            const auto fixed=Axis::fixed(5,2), inner=Axis::fixed(7,2);
            const auto rect=Axis::fixed(5,3), k3=Axis::fixed(7,3);
            const auto irregular=Axis::atom({1,3,1},{7,19,3});
            const auto empty=Axis::fixed(0,2);
            const Z alpha(1.25,-.5), beta(-.375,.75);
            for (auto u : {Uplo::Upper,Uplo::Lower}) {
                for (auto fc : {Format::Dense,Format::Tiled,Format::AtomPair}) {
                    run(g,Format::Dense,Format::Dense,fc,Structure::General,u,
                        fixed,inner,fixed,'N','N',alpha,beta,false);
                    run(g,Format::Dense,Format::Dense,fc,Structure::General,u,
                        fixed,k3,rect,'C','T',alpha,Z{},false);
                    run(g,Format::Tiled,Format::AtomPair,fc,Structure::General,u,
                        fixed,k3,rect,'T','C',alpha,beta,false);
                }
                for (auto s : {Structure::Triangular,Structure::Hermitian})
                    for (auto fc : {Format::Tiled,Format::AtomPair}) {
                        run(g,Format::Dense,Format::Dense,fc,s,u,
                            fixed,inner,fixed,'C','T',alpha,beta,true);
                        run(g,Format::Tiled,Format::AtomPair,fc,s,u,
                            fixed,k3,fixed,'N','C',alpha,Z{},false);
                        run(g,Format::AtomPair,Format::Tiled,fc,s,u,
                            fixed,empty,fixed,'T','N',alpha,beta,true);
                        run(g,Format::AtomPair,Format::Tiled,fc,s,u,
                            fixed,inner,fixed,'N','N',Z{},beta,false);
                    }
                run(g,Format::AtomPair,Format::AtomPair,Format::AtomPair,Structure::Hermitian,u,
                    irregular,Axis::atom({3,1,2}),irregular,'C','C',alpha,beta,true);
            }
            if (!g.rank()) std::cout<<"Selected output triangle checks passed\n";
        }
        ddla::DDLA_CHECK(ddla::ddlaDestroy(handle));
        MPI_Finalize();
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        MPI_Abort(MPI_COMM_WORLD,1);
    }
}
