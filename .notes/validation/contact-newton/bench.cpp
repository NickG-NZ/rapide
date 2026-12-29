// Built in the Modal overlay as examples/gpu_foot_benchmark.cpp.
#include "examples/foot_ground.hpp"
#include "rapide/maximal/constraints.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <vector>

using namespace rapide;
using namespace rapide::gpu;
using Clock = std::chrono::steady_clock;
using Mode = Experiment;
constexpr double dt = .001;
constexpr int ids[] = {5768, 5776, 31641, 31649, 26355, 26363, 20599};
std::ofstream trials("trials.csv"), results("results.csv"), details("impacts.csv"),
    live("live.csv"), matches("matches.csv"), reference("reference.csv");
struct Arm {
  const char *label;
  Mode mode;
  bool reduce;
};

std::vector<State> initial(const Model &m, const examples::Feet &feet,
                           int n, bool landing, bool grid) {
  std::vector<State> states;
  states.reserve(n);
  for (int i = 0; i < n; ++i) {
    auto &s = states.emplace_back(examples::foot_start(m, feet, landing, i));
    if (grid) {
      for (int j = 1; j < int(s.bodies.size()); ++j)
        s.bodies[j].pose.position.z() += .0002 * (i / 8) / 4096;
    }
  }
  return states;
}

double millis(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void compare(const std::string &key, const Model &m,
             const std::vector<State> &a, const std::vector<State> &b) {
  double dv = 0, dw = 0, dp = 0;
  for (int w = 0; w < int(a.size()); ++w) {
    Vec3 momentum = Vec3::Zero();
    for (int j = 1; j < int(m.bodies.size()); ++j) {
      const auto &x = a[w].bodies[j], &y = b[w].bodies[j];
      auto d = x.velocity - y.velocity;
      dv = std::max(dv, d.norm());
      dw = std::max(dw, (x.pose.orientation*x.omega - y.pose.orientation*y.omega).norm());
      momentum += m.bodies[j].mass * d;
    }
    dp = std::max(dp, momentum.norm());
  }
  matches << key << ',' << dv << ',' << dw << ',' << dp << '\n';
}

void replay(BatchSimulator &batch, DeviceContactBatch input, const std::string &label,
            int k, ContactSolverOptions opt, bool elimination, bool profile, bool smoke) {
  const auto n = batch.world_count();
  std::vector<Arm> arms = elimination ?
      std::vector<Arm>{{"full",Mode::Matched,false},{"reduced",Mode::Matched,true}} :
      std::vector<Arm>{{"hybrid",Mode::Hybrid,true},{"admm",Mode::Admm,true},
                       {"newton",Mode::Newton,true}};
  opt.snapshot = true;
  opt.mixed_elimination = false;
  opt.warm_start = !elimination;
  opt.sticking_predictor = false;
  std::ostringstream title;
  title << label << ',' << k << ',' << n << ',' << opt.penalty << ',' << profile;
  const std::string key = title.str();
  auto run = [&](const Arm &a, bool diagnostic) {
    opt.eliminate_joints = a.reduce;
    opt.experiment = a.mode;
    opt.verify_inputs = diagnostic;
    auto start = Clock::now();
    batch.step_with_contacts(dt,input,opt);
    return millis(start);
  };
  if (!profile) {
    int nwarm = smoke ? 1 : 10, count = smoke ? 1 : 6;
    for (int t = -nwarm; t < count; ++t) {
      for (int i = 0; i < int(arms.size()); ++i) {
        int j = (i + t + 30) % int(arms.size());
        const auto &a = arms[j];
        double ms = run(a,false);
        if (t>=0) trials << key << ',' << a.label << ',' << t << ',' << i << ',' << ms << '\n';
      }
    }
  }
  std::vector<State> base;
  std::vector<unsigned long long> tags(n);
  for (int i=0; i<int(arms.size()); ++i) {
    const auto &a = arms[i];
    run(a,!profile && !elimination);
    auto timing = batch.timings();
    const auto r = batch.contact_reports();
    int failed=0, maxit=0, peak=0, corrected=0, contacts=0, loaded=0, reduced=0;
    long long it=0, attempts=0, evals=0, successes=0, factors=0, shifts=0;
    double residual=0, worst=0;
    unsigned long long tag=0;
    for (int w=0; w<int(n); ++w) {
      const auto &x = r[w];
      if (!elimination && !profile) {
        if (i && tags[w]!=x.input_tag) throw std::runtime_error("unequal contact problems");
        tags[w] = x.input_tag;
        tag = 31*tag+x.input_tag;
        if (x.contacts && !x.input_tag) throw std::runtime_error("missing contact fingerprint");
      }
      if (x.used_mixed_precision || x.used_fallback || x.contacts>10 ||
          (x.contacts && x.eliminated_joints != a.reduce))
        throw std::runtime_error("unexpected solver dispatch");
      if ((a.mode==Mode::Matched || a.mode==Mode::Admm) && x.attempts)
        throw std::runtime_error("unexpected refinement");
      if (a.mode==Mode::Newton && x.contacts && (x.iterations || x.factors || !x.attempts))
        throw std::runtime_error("unexpected Newton path");
      double error = std::max({x.primal_error,x.dual_error,x.feasibility_error,
                               x.complementarity_error,x.friction_error});
      if (x.status==0 && (error>1e-8 || !std::isfinite(error)))
        throw std::runtime_error("accepted above tolerance");
      if (!x.status) residual=std::max(residual,error);
      worst=std::max(worst,error);
      if (x.status) ++failed;
      maxit=std::max(maxit,x.iterations);
      peak=std::max(peak,x.evaluations);
      it+=x.iterations; attempts+=x.attempts; evals+=x.evaluations;
      successes+=x.corrections; corrected+=x.corrections>0;
      factors+=x.factors; shifts+=x.shifts;
      contacts+=x.contacts>0; reduced+=x.eliminated_joints;
      double load=0;
      for(int j=0;j<x.contacts;++j) load+=x.impulses[x.rows-3*x.contacts+3*j];
      loaded+=load>1e-8;
      if (!profile && n==32768 && std::find(std::begin(ids),std::end(ids),w)!=std::end(ids))
        details << key << ',' << a.label << ',' << w << ',' << x.input_tag << ','
                << x.status << ',' << x.iterations << ',' << x.attempts << ','
                << x.evaluations << ',' << x.corrections << ',' << error << '\n';
    }
    results << key << ',' << a.label << ',' << failed << ',' << contacts << ',' << loaded
            << ',' << reduced << ',' << r[0].rows << ',' << it << ',' << maxit << ','
            << attempts << ',' << evals << ',' << peak << ',' << successes << ',' << corrected
            << ',' << factors << ',' << shifts << ',' << residual << ',' << worst << ',' << tag
            << ',' << batch.workspace_bytes() << ',' << timing.rows_ms << ',' << timing.matrix_ms
            << ',' << timing.decomposition_ms << ',' << timing.reconstruction_ms << ','
            << timing.integration_ms << std::endl;
    if (!profile && !failed) {
      if (i==0) base=batch.states();
      else if (!base.empty()) compare(key+","+arms[0].label+","+a.label,batch.model(),base,batch.states());
    }
  }
  std::cout << "done " << key << std::endl;
}

void fixed(std::string name, std::string kind, bool profile, bool smoke) {
  const auto m=examples::robot_model(name);
  const auto feet=examples::robot_feet(name);
  bool grid=kind=="grid", landing=grid || kind=="landing" || kind=="touchdown", slide=kind=="slide";
  int n=grid?32768:4096;
  auto starts=initial(m,feet,n,landing,grid);
  JointSolverOptions cfg;
  cfg.profile=profile;
  BatchSimulator batch(m,n,0,cfg);
  examples::Ground ground(m,feet,n);
  for(double rho : {.03,1.}) {
    if (smoke && rho==1.) continue;
    batch.set_states(starts);
    ContactSolverOptions opt;
    opt.penalty=rho;
    opt.mixed_elimination=false;
    if (grid || slide) opt.joint_baumgarte=.2;
    const int last=grid?13:slide?(name=="g1"?968:386):kind=="touchdown"?13:landing?14:8;
    for(int k=0; k<=last; ++k) {
      auto input=ground.detect(batch);
      if (cudaDeviceSynchronize()!=cudaSuccess) throw std::runtime_error("detection failed");
      if (k==last || (grid && k>=9) || (slide && k==last-1)) {
        replay(batch,input,name+"_"+kind,k,opt,false,profile,smoke);
        if (!grid && !slide) replay(batch,input,name+"_"+kind,k,opt,true,profile,smoke);
      }
      if (k==last) break;
      try { batch.step_with_contacts(dt,input,opt); }
      catch(const std::exception &e) {
        std::cerr << name << ',' << kind << ',' << k << ',' << rho << ',' << e.what() << std::endl;
        reference << name << ',' << kind << ',' << rho << ',' << k << ",failure\n";
        break;
      }
    }
  }
}


// Live runs include detection and stop at the first refused step. Every arm
// starts from the same initial conditions and then follows its own trajectory.
void rollout(std::string name, bool landing, bool grid, double rho, bool deployed=false) {
  const auto m=examples::robot_model(name);
  const auto feet=examples::robot_feet(name);
  int n=grid?32768:4096, steps=grid?200:50;
  auto start=initial(m,feet,n,landing,grid);
  BatchSimulator batch(m,n);
  examples::Ground ground(m,feet,n);
  std::vector<Arm> arms={{"hybrid",Mode::Hybrid,true},{"admm",Mode::Admm,true},
                         {"newton",Mode::Newton,true}};
  if (deployed) {
    arms.clear();
    arms.push_back({"live_reduced",Mode::Production,true});
    arms.push_back({"live_full",Mode::Production,false});
  }
  const std::string label=name+(grid?"_grid":landing?"_landing":"_support");
  std::vector<bool> stopped(arms.size(),false);
  for(int t=-1;t<(grid?1:3);++t) {
    for(int j=0;j<int(arms.size());++j) {
      int index=(t+1+j)%arms.size();
      const auto a=arms[index];
      if (stopped[index]) continue;
      batch.set_states(start);
      ContactSolverOptions opt;
      opt.penalty=rho;
      opt.experiment=a.mode;
      opt.eliminate_joints=a.reduce;
      opt.mixed_elimination=a.mode==Mode::Production;
      if (grid) opt.joint_baumgarte=.2;
      const int target=t<0?10:steps;
      int k=0;
      double ms=0, slowest=0;
      bool refused=false;
      for(;k<target;++k) {
        auto begin=Clock::now();
        try {
          batch.step_with_contacts(dt,ground.detect(batch),opt);
        } catch(const std::runtime_error &e) {
          if (std::string(e.what()).find("not committed")==std::string::npos) throw;
          double wall=millis(begin);
          ms+=wall; slowest=std::max(slowest,wall);
          std::cerr << label << ',' << a.label << ',' << t << ',' << k << ',' << rho
                    << ',' << e.what() << std::endl;
          refused=true;
          break;
        }
        double wall=millis(begin);
        ms+=wall; slowest=std::max(slowest,wall);
      }
      if (t<0) continue;
      double gap=0,closure=0;
      if (!refused) {
        auto state=batch.states();
        for(int w=0;w<(grid?n:8);++w) {
          const auto &s=state[w];
          for(const auto &f:feet.spheres)
            gap=std::min(gap,world_point(m,s,f.body,f.center).z()-f.radius);
          closure=std::max(closure,maximal::assemble_constraints(m,s).position_error());
        }
      }
      stopped[index]=refused;
      live << label << ',' << n << ',' << rho << ',' << a.label << ',' << t << ','
           << k << ',' << ms << ',' << slowest << ',' << refused << ',' << closure << ','
           << -gap << ',' << (!refused && gap> -1e-4 && closure<1e-4) << std::endl;
    }
  }
  std::cout << "live " << label << " rho=" << rho << std::endl;
}

// Independent checks in world coordinates on the most divergent accepted
// impact. Use the pre-integration arms and the solved body velocities.
void audit(bool tight) {
  std::ofstream out("audit.csv"), points("points.csv");
  out << std::setprecision(16)
      << "k,rho,arm,n,over_1e_5,over_1e_3,world,body,dv,tag,it,attempts,successes,report_error,joint_error,momentum_error,px,py,pz\n";
  points << std::setprecision(16)
         << "k,rho,arm,world,slot,body,mu,gap,px,py,pn,vx,vy,vn_biased,feasibility,pn_vn,disk_error\n";
  constexpr int n=32768;
  const auto m=examples::robot_model("h1");
  const auto feet=examples::robot_feet("h1");
  BatchSimulator batch(m,n);
  examples::Ground ground(m,feet,n);
  for(double rho:{.03,1.}) {
    if(tight && rho==1.) break;
    auto states=initial(m,feet,n,true,true);
    constexpr int target=22677;
    batch.set_states(states);
    ContactSolverOptions opt;
    opt.penalty=rho;
    opt.joint_baumgarte=.2;
    opt.mixed_elimination=false;
    for(int k=0;k<12;++k) batch.step_with_contacts(dt,ground.detect(batch),opt);
    for(int k=12;k<=(rho==1.?13:12);++k) {
      auto before=batch.states();
      auto input=ground.detect(batch);
      auto cfg=opt;
      if(tight) {
        cfg.tolerance=cfg.impulse_tolerance=1.e-10;
        cfg.max_iterations=10000;
      }
      cfg.snapshot=true;
      cfg.verify_inputs=true;
      if(tight) {
        // Report ALL refusals before replaying just the chosen height.
        std::ofstream refusals("refusals.csv");
        refusals << "arm,world,status,it,tag,attempts,evals,error\n";
        for(auto mode:{Mode::Hybrid,Mode::Admm}) {
          cfg.experiment=mode;
          batch.step_with_contacts(dt,input,cfg);
          auto rr=batch.contact_reports();
          for(int id=0;id<n;++id) {
            const auto &x=rr[id];
            if(x.status || id==target)
              refusals << (mode==Mode::Hybrid?"hybrid":"admm") << ',' << id << ','
                  << x.status << ',' << x.iterations << ',' << x.input_tag << ','
                  << x.attempts << ',' << x.evaluations << ',' << std::setprecision(16)
                  << std::max({x.primal_error,x.dual_error,x.feasibility_error,
                               x.complementarity_error,x.friction_error}) << '\n';
          }
        }
        // Batch commit is atomic, so refuse to read candidate velocities
        // from a failed grid. Replicate the target height from initialization.
        auto repeated=states[target];
        std::fill(states.begin(),states.end(),repeated);
        batch.set_states(states);
        for(int j=0;j<12;++j) batch.step_with_contacts(dt,ground.detect(batch),opt);
        before=batch.states();
        input=ground.detect(batch);
      }
      cfg.experiment=Mode::Hybrid;
      batch.step_with_contacts(dt,input,cfg);
      const auto a=batch.states();
      const auto ra=batch.contact_reports();
      cfg.experiment=Mode::Admm;
      batch.step_with_contacts(dt,input,cfg);
      const auto b=batch.states();
      const auto rb=batch.contact_reports();
      double peak=0;
      int worst=-1,body=-1,large=0,small=0;
      for(int w=0;w<n;++w) {
        if(ra[w].status || rb[w].status || ra[w].input_tag!=rb[w].input_tag)
          throw std::runtime_error("unmatched audit");
        double diff=0;
        for(int i=1;i<int(m.bodies.size());++i) {
          double d=(a[w].bodies[i].velocity-b[w].bodies[i].velocity).norm();
          diff=std::max(diff,d);
          if(d>peak) {peak=d;worst=w;body=i;}
        }
        large+=diff>1.e-3;
        small+=diff>1.e-5;
      }
      if(worst<0) throw std::runtime_error("no difference to audit");
      int w=tight?target:worst;
      std::vector<DeviceContact> contacts(input.capacity);
      if(cudaMemcpy(contacts.data(),input.contacts+w*input.capacity,
                    sizeof(DeviceContact)*contacts.size(),cudaMemcpyDeviceToHost)!=cudaSuccess)
        throw std::runtime_error("contact download");
      auto joints=maximal::assemble_constraints(m,before[w]);
      auto check=[&](const char *arm,const State &s,const ContactSolveReport &r) {
        Vec3 p=Vec3::Zero(),dp=Vec3::Zero();
        for(int i=1;i<int(m.bodies.size());++i)
          dp+=m.bodies[i].mass*(s.bodies[i].velocity-before[w].bodies[i].velocity
                                -dt*Vec3{0,0,-9.81});
        for(int i=0;i<r.contacts;++i) {
          const auto &c=contacts[i];
          if(c.a!=0 || c.normal.z!=1) throw std::runtime_error("unexpected normal");
          const auto &old=before[w].bodies[c.b];
          const auto &now=s.bodies[c.b];
          Vec3 lever=Vec3{c.point.x,c.point.y,c.point.z}-old.pose.position;
          Vec3 v=now.velocity+(old.pose.orientation*now.omega).cross(lever);
          v.z()+=(.01*std::min(c.gap+1.e-8,0.)+std::max(c.gap-1.e-8,0.))/dt;
          const auto *x=r.impulses+r.rows-3*r.contacts+3*i;
          Vec3 impulse{x[1],x[2],x[0]};
          p+=impulse;
          Eigen::Vector2d trial=(impulse-v).head<2>();
          double limit=c.friction*std::max(0.,x[0]);
          if(trial.norm()>limit) trial*=limit/trial.norm();
          points << k << ',' << rho << ',' << arm << ',' << w << ',' << i << ','
                 << c.b << ',' << c.friction << ',' << c.gap << ',' << x[1] << ','
                 << x[2] << ',' << x[0] << ',' << v.x() << ',' << v.y() << ',' << v.z()
                 << ',' << std::max({0.,-x[0],-v.z()}) << ',' << std::abs(x[0]*v.z())
                 << ',' << (trial-impulse.head<2>()).norm() << '\n';
        }
        double joint=(joints.jacobian*maximal::velocities(m,s)+.2/dt*joints.residual)
                         .lpNorm<Eigen::Infinity>();
        double error=std::max({r.primal_error,r.dual_error,r.feasibility_error,
                               r.complementarity_error,r.friction_error});
        out << k << ',' << rho << ',' << arm << ',' << n << ',' << small << ','
            << large << ',' << w << ',' << body << ',' << peak << ',' << r.input_tag
            << ',' << r.iterations << ',' << r.attempts << ',' << r.corrections << ','
            << error << ',' << joint << ',' << (p-dp).norm() << ',' << p.x() << ','
            << p.y() << ',' << p.z() << std::endl;
      };
      check("hybrid",a[w],ra[w]);
      check("admm",b[w],rb[w]);
      if(k==12 && rho==1.) batch.step_with_contacts(dt,input,opt);
    }
  }
}

int main(int argc,char **argv) try {
  const std::string phase=argc>1?argv[1]:"smoke";
  bool smoke=phase=="smoke";
  for (auto *s:{&trials,&results,&details,&matches,&live}) *s << std::setprecision(13);
  std::string key="case,k,n,rho,profile,";
  trials << key << "arm,trial,order,ms\n";
  results << key << "arm,failed,with_contacts,loaded,reduced,rows,it,peak_it,attempts,evals,peak_eval,successes,corrected,factors,penalty_changes,max_accepted_error,max_checked_error,input_tag,bytes,assembly_ms,elimination_ms,solver_ms,recovery_ms,integration_ms\n";
  details << key << "arm,world,input_tag,status,it,attempts,evals,successes,error\n";
  matches << key << "base,other,dv,domega,net_impulse_delta\n";
  live << "case,n,rho,arm,trial,completed,wall_ms,worst_step_ms,refused,closure,penetration,geometry_ok\n";
  reference << "model,case,rho,k,status\n";
  for(bool profile:{false,true}) {
    if(smoke && profile) continue;
    if (smoke || phase=="frozen") {
      for (auto robot:{"h1","g1","anymal_c"}) {
        if(smoke && std::string(robot)!="h1") continue;
        fixed(robot,"support",profile,smoke);
        fixed(robot,"landing",profile,smoke);
      }
    }
    if(phase=="touchdown") {
      for(auto robot:{"h1","g1","anymal_c"}) fixed(robot,"touchdown",profile,false);
    }
    if(smoke || phase=="stress") {
      fixed("h1","grid",profile,smoke);
      fixed("h1","slide",profile,smoke);
      if(!smoke) fixed("g1","slide",profile,smoke);
    }
  }
  if(phase=="audit" || phase=="tight") audit(phase=="tight");
  if(phase=="live") {
    for(double penalty:{.03,1.}) {
      rollout("h1",true,true,penalty);
      for(auto robot:{"h1","g1","anymal_c"})
        for(bool landing:{false,true}) rollout(robot,landing,false,penalty);
    }
  }
  if (phase=="deployed") {
    for (auto robot:{"h1","g1","anymal_c"})
      for(bool landing:{false,true}) rollout(robot,landing,false,.03,true);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
