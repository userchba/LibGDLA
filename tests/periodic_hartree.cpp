#include <gdla/contractions/periodic_hartree.hpp>
#include <iostream>

namespace {
using H=gdla::contractions::PeriodicHartree;
using Z=std::complex<double>;
using Tile=H::Tile;

// Independent scalar contraction, including both endpoints, non-real
// coefficients, a shifted mesh and translations outside its first cell.
void run(int rank,int ranks,bool gpu) {
    H::Basis basis{{0,1},{1,1}};
    const std::vector<H::Point> k{{.125,0,0},{.625,0,0}};
    H::Blocks c;
    Tile metric({2,2});
    metric(0,0)=2;
    metric(0,1)=metric(1,0)=.3;
    metric(1,1)=1;
    std::vector<Tile> density;
    Z vertex[2][2][2][2]{};
    for (int l=0; l<2; ++l) {
        Tile d({2,2});
        d(0,0)=.7;
        d(1,1)=-.2;
        d(0,1)=Z(.1,.3*(l+1));
        d(1,0)=std::conj(d(0,1));
        density.push_back(d);
    }
    for (int i : {0,1}) for (int j : {0,1}) for (int r : {-1,0,2}) {
        Tile t({1,1,1});
        t(0,0,0)=Z(.21+.05*r-.1*i,.07+.06*j);
        if ((1+r+4*i+2*j)%ranks==rank) c[i][{j,{r,0,0}}]=t;
        for (int l : {0,1}) {
            Z z=t(0,0,0)*std::exp(Z(0,2*std::acos(-1.)*k[l][0]*r));
            vertex[l][i][i][j]+=z;
            vertex[l][i][j][i]+=std::conj(z);
        }
    }
    auto result=H::compute(MPI_COMM_WORLD,basis,basis,k,c,metric,density,gpu);
    double err=0;
    for (int l : {0,1}) for (int i : {0,1}) for (int j : {0,1}) {
        Z ref{};
        for (int m : {0,1}) for (int a : {0,1}) for (int b : {0,1})
            for (int x : {0,1}) for (int y : {0,1})
                ref+=vertex[l][a][i][j]*metric(a,b)*vertex[m][b][x][y]*density[m](y,x);
        double e=std::abs(ref-result.at(l)(i,j));
        if (!(e<1e-12)) throw std::runtime_error("Hartree direct reference mismatch");
        err=std::max(err,e);
    }
    if (!rank) std::cout<<"Hartree ranks="<<ranks<<" gpu="<<gpu<<" error="<<err<<std::endl;
    if (rank==0) density.pop_back();
    bool caught=false;
    try { H::compute(MPI_COMM_WORLD,basis,basis,k,c,metric,density,gpu); }
    catch (const std::exception&) { caught=true; }
    if (!caught) throw std::runtime_error("Invalid rank-local density accepted");
}

// Multi-atom unequal AO/aux bases, shifted 3D k-mesh, non-real C, non-Hermitian
// trial density, and multiple R vectors outside the first cell (including ranks
// that own zero C tiles when ranks > tile count).
void run_multi_atom_parity(int rank,int ranks,bool gpu) {
    const H::Basis ao{{0,3},{2,2},{5,4}};
    const H::Basis aux{{0,5},{2,3},{5,6}};
    const std::size_t nao=9, naux=14;
    std::map<int,int> aoff{{0,0},{2,3},{5,5}}, uoff{{0,0},{2,5},{5,8}};
    std::vector<H::Point> k;
    for (int kx=0; kx<3; ++kx)
        for (int ky=0; ky<2; ++ky)
            for (int kz=0; kz<2; ++kz)
                k.push_back({(kx+.25)/3., (ky+.5)/2., (kz+.125)/2.});
    const std::size_t nk=k.size();

    Tile metric({naux,naux});
    for (std::size_t a=0; a<naux; ++a)
        for (std::size_t b=0; b<naux; ++b)
            metric(a,b)=Z(.15*std::cos(.7*a-.3*b)+(a==b ? 1.5 : 0.),
                          a==b ? 0. : .05*std::sin(.4*(double(a)-double(b))));

    // Intentionally non-Hermitian complex density to exercise both D_plus and D_minus paths.
    std::vector<Tile> density;
    density.reserve(nk);
    for (std::size_t l=0; l<nk; ++l) {
        Tile d({nao,nao});
        for (std::size_t x=0; x<nao; ++x)
            for (std::size_t y=0; y<nao; ++y)
                d(x,y)=Z(.11*std::sin(.3*l+.5*x-.2*y), .09*std::cos(.4*l-.3*x+.7*y));
        density.push_back(std::move(d));
    }

    const std::vector<std::array<int,3>> cells{{-1,0,0},{0,0,0},{1,-1,0},{2,1,-1},{0,2,1}};
    H::Blocks c_local, c_all;
    int id=0;
    for (const auto& [i,p] : ao) {
        const std::size_t b=aux.at(i);
        for (const auto& [j,q] : ao) {
            for (const auto& r : cells) {
                ++id;
                if ((id+i+j)%5==0) continue; // sparse support
                Tile t({b,p,q});
                for (std::size_t mu=0; mu<b; ++mu)
                    for (std::size_t s=0; s<p; ++s)
                        for (std::size_t u=0; u<q; ++u)
                            t(mu,s,u)=Z(.07*std::cos(.2*id+.3*mu+.5*s-.4*u),
                                        .06*std::sin(.1*id-.4*mu+.2*s+.6*u));
                if (id%ranks==rank) c_local[i][{j,r}]=t;
                c_all[i][{j,r}]=std::move(t);
            }
        }
    }

    auto result=H::compute(MPI_COMM_WORLD,ao,aux,k,c_local,metric,density,gpu);

    // Exact naive per-(i,j,R), per-k reference (no unique-R factoring).
    const double two_pi=2.*std::acos(-1.);
    std::vector<Z> ref_charge(naux,Z{});
    for (const auto& [i,row] : c_all) for (const auto& [jr,c] : row) {
        const auto& [j,r]=jr;
        const std::size_t b=aux.at(i), p=ao.at(i), q=ao.at(j);
        for (std::size_t l=0; l<nk; ++l) {
            const Z ph=std::polar(1.,two_pi*(k[l][0]*r[0]+k[l][1]*r[1]+k[l][2]*r[2]));
            for (std::size_t mu=0; mu<b; ++mu) {
                Z r0{}, r1{};
                for (std::size_t s=0; s<p; ++s) for (std::size_t t=0; t<q; ++t) {
                    const std::size_t x=aoff.at(i)+s, y=aoff.at(j)+t;
                    r0+=c(mu,s,t)*ph*density[l](y,x);
                    r1+=c(mu,s,t)*ph*std::conj(density[l](x,y));
                }
                ref_charge[uoff.at(i)+mu]+=r0+std::conj(r1);
            }
        }
    }
    std::vector<Z> ref_pot(naux,Z{});
    for (std::size_t a=0; a<naux; ++a)
        for (std::size_t b=0; b<naux; ++b)
            ref_pot[a]+=metric(a,b)*ref_charge[b];
    std::vector<Tile> ref_out;
    for (std::size_t l=0; l<nk; ++l) ref_out.emplace_back(RI::Shape_Vector{nao,nao});
    for (const auto& [i,row] : c_all) for (const auto& [jr,c] : row) {
        const auto& [j,r]=jr;
        const std::size_t b=aux.at(i), p=ao.at(i), q=ao.at(j);
        for (std::size_t s=0; s<p; ++s) for (std::size_t t=0; t<q; ++t) {
            Z p0{}, p1{};
            for (std::size_t mu=0; mu<b; ++mu) {
                const Z pot=ref_pot[uoff.at(i)+mu];
                p0+=c(mu,s,t)*pot;
                p1+=c(mu,s,t)*std::conj(pot);
            }
            const std::size_t x=aoff.at(i)+s, y=aoff.at(j)+t;
            for (std::size_t l=0; l<nk; ++l) {
                const Z ph=std::polar(1.,two_pi*(k[l][0]*r[0]+k[l][1]*r[1]+k[l][2]*r[2]));
                ref_out[l](x,y)+=ph*p0;
                ref_out[l](y,x)+=std::conj(ph*p1);
            }
        }
    }

    double err=0;
    for (std::size_t l=0; l<nk; ++l)
        for (std::size_t x=0; x<nao; ++x)
            for (std::size_t y=0; y<nao; ++y)
                err=std::max(err,std::abs(result.at(l)(x,y)-ref_out[l](x,y)));
    if (!(err<1e-11)) throw std::runtime_error("Multi-atom Hartree parity mismatch");

    // Also test a 1-tile C where ranks > 1 leaves idle ranks with empty cs.
    H::Blocks c_one;
    if (rank==0) c_one[0][{2,cells[0]}]=c_all.at(0).at({2,cells[0]});
    auto one_res=H::compute(MPI_COMM_WORLD,ao,aux,k,c_one,metric,density,gpu);
    if (one_res.size()!=nk) throw std::runtime_error("Empty-rank Hartree result size mismatch");
    if (!rank) std::cout<<"Hartree multi-atom parity ranks="<<ranks<<" gpu="<<gpu<<" nk="<<nk<<" error="<<err<<std::endl;
}
} // namespace
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        const bool gpu=argc>1 && std::string(argv[1])=="--gpu";
        run(rank,ranks,gpu);
        run_multi_atom_parity(rank,ranks,gpu);
    } catch (const std::exception& e) {
        std::cerr<<"Rank "<<rank<<": "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}
