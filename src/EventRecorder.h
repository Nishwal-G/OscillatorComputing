#pragma once
// Optional diagnostics; never draws random numbers or changes switching times.
#include "Types.h"
#include <fstream>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <string>
#include <vector>
#include <stdexcept>
namespace modern {
class EventRecorder {
    std::ofstream out;
    std::vector<double> q0, trap0, ex, ey;
    std::vector<long long> cycles;
    const SimulationConfig& c;
    double coordinate(const State& s, int i) const {
        return (s.positions(2*i)-s.reference_pos(2*i))*ex[i]
             +(s.positions(2*i+1)-s.reference_pos(2*i+1))*ey[i];
    }
    double trap(const State& s,int i) const {return s.trap_offsets(2*i)*ex[i]+s.trap_offsets(2*i+1)*ey[i];}
public:
    EventRecorder(const std::string& path,const SimulationConfig& config,const State& s):c(config) {
        const char* enabled=std::getenv("ROWERS_RECORD_EVENTS");
        if (!enabled || std::string(enabled)!="1") return;
        out.open(path); if(!out) throw std::runtime_error("Cannot open event log");
        out << "time,bead,event_type,direction,cycle_index,q\n" << std::setprecision(17);
        for(int i=0;i<c.num_beads;++i){ex.push_back(std::cos(c.angles[i]));ey.push_back(std::sin(c.angles[i]));cycles.push_back(0);q0.push_back(coordinate(s,i));trap0.push_back(trap(s,i));}
    }
    void feedback(double t,const State& s) {
        if(!out.is_open())return;
        for(int i=0;i<c.num_beads;++i){double v=trap(s,i); if(v!=trap0[i])out<<t<<","<<i<<",stroke_switch,"<<(v>trap0[i]?1:-1)<<","<<cycles[i]<<","<<coordinate(s,i)<<"\n";trap0[i]=v;}
        if(!out)throw std::runtime_error("Event write failed");
    }
    void advanced(double t,double dt,const State& s) {
        if(!out.is_open())return;
        for(int i=0;i<c.num_beads;++i){double q=coordinate(s,i),old=q0[i];
            int direction=(old<0 && q>=0)?1:((old>0 && q<=0)?-1:0);
            if(direction){double tc=t+dt*(-old)/(q-old);if(direction>0)++cycles[i];out<<tc<<","<<i<<",reference_crossing,"<<direction<<","<<cycles[i]<<",0\n";}
            q0[i]=q;
        }
        if(!out)throw std::runtime_error("Event write failed");
    }
};
// A deliberately phenomenological exponent experiment, NOT a wall tensor.
// Matched to Oseen at r_ref. Reject non-SPD tensors rather than regularising them.
inline void eventlabKernel(const SimulationConfig& c,const State& s,MatrixXd& H) {
    const char* option=std::getenv("ROWERS_TEST_R3_REFERENCE");if(!option)return;
    if(c.mobility!=MobilityType::OSEEN || c.temperature!=0)throw std::runtime_error("Test r^-3 kernel requires Oseen and temperature=0 (no stochastic drift implemented)");
    char* end=nullptr;double ref=std::strtod(option,&end);
    if(!end || *end || !std::isfinite(ref) || ref<=0)throw std::runtime_error("Invalid r3 reference distance");
    for(int i=0;i<c.num_beads;++i)for(int j=0;j<i;++j){double r2=(s.positions.segment<2>(2*i)-s.positions.segment<2>(2*j)).squaredNorm();
        H.block<2,2>(2*i,2*j)*=ref*ref/r2;H.block<2,2>(2*j,2*i)*=ref*ref/r2;}
    Eigen::LLT<MatrixXd> test(H);
    if(!H.allFinite() || test.info()!=Eigen::Success)throw std::runtime_error("Test r3 mobility not positive definite");
}
}
