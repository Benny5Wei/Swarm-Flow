#include <optimizer/poly_traj_optimizer.h>
#include <chrono>
using namespace ego_planner;
extern "C" int swarmformation_optimizer_abi() {return 1;}
// Seeds: [aircraft, waypoint, xyz]. Output: [aircraft, piece, xyz, descending coefficient].
// All derivatives at original start/end are zero. Call only after coordinated braking.
extern "C" int swarmformation_optimize(int fleet,int knots,const double* seeds,const double* durations,
 const double* points,int count,int sweeps,double final_heading,double* output_times,double* output_coeffs,int* status) {
 try {
  if(!std::isfinite(final_heading))return -1;
  if(fleet<3||fleet>5||knots<3||knots>65||count<0||count>1000000||sweeps<0||sweeps>5)return -1;
  int pieces=knots-1;
  auto map=std::make_shared<GridMap>();
  for(int i=0;i<count;++i){Eigen::Vector3d p=Eigen::Map<const Eigen::Vector3d>(points+3*i);if(!p.allFinite())return -1;map->add(p);}
  Eigen::VectorXd times=Eigen::Map<const Eigen::VectorXd>(durations,pieces);
  if(!times.allFinite()||(times.array()<.1).any()||times.sum()>360)return -1;
  std::vector<Eigen::Matrix3d> starts(fleet),ends(fleet);
  std::vector<Eigen::MatrixXd> inner(fleet);
  std::vector<Eigen::Vector3d> slots;
  SwarmTrajData peers(fleet);
  for(int i=0;i<fleet;++i){
   Eigen::Map<const Eigen::Matrix<double,3,Eigen::Dynamic>> p(seeds+i*knots*3,3,knots);
   if(!p.allFinite())return -1;
   starts[i].setZero();ends[i].setZero(); starts[i].col(0)=p.col(0);ends[i].col(0)=p.col(knots-1);
   slots.push_back(p.col(knots-1));inner[i]=p.middleCols(1,knots-2);
   poly_traj::MinJerkOpt seed;seed.reset(starts[i],ends[i],pieces);seed.generate(inner[i],times);
   peers[i].drone_id=i;peers[i].start_time=0;peers[i].traj=seed.getTraj();peers[i].duration=times.sum();
  }
  ros::NodeHandle nh; nh.values={
   {"optimization/constrain_points_perPiece",12},{"optimization/weight_obstacle",5000},
   {"optimization/weight_swarm",5000},{"optimization/weight_feasibility",1000},
   {"optimization/weight_sqrvariance",.1},{"optimization/weight_time",1},
   {"optimization/weight_formation",10000},{"optimization/obstacle_clearance",1.65},
   {"optimization/swarm_clearance",1.4},{"optimization/formation_type",0},
   {"optimization/max_vel",1.0},{"optimization/max_acc",.5}};
  if(sweeps==0){ // Diagnostic only: output buffers receive objective gradients, not a trajectory.
   PolyTrajOptimizer opt;opt.setParam(nh);opt.setCollectionFormation(slots,final_heading);opt.setEnvironment(map);
   opt.setDroneId(0);opt.setSwarmTrajs(&peers);Eigen::VectorXd a,b;
   opt.auditObjective(starts[0],ends[0],inner[0],times,a,b);
   // Each output coefficient buffer has ample room for both vectors.
   std::memcpy(output_coeffs,a.data(),a.size()*sizeof(double));
   std::memcpy(output_coeffs+a.size(),b.data(),b.size()*sizeof(double));
   status[0]=a.size();return 1;
  }
  for(int sweep=0;sweep<sweeps;++sweep)for(int i=0;i<fleet;++i){
   PolyTrajOptimizer opt;opt.setParam(nh);opt.setCollectionFormation(slots,final_heading);opt.setEnvironment(map);
   opt.setDroneId(i);opt.setSwarmTrajs(&peers);
   opt.setControlPoints(Eigen::MatrixXd::Zero(3,12*pieces+1));
   auto traj=peers[i].traj;auto ts=traj.getDurations();
   for(int j=1;j<pieces;++j)inner[i].col(j-1)=traj.getJuncPos(j);
   Eigen::MatrixXd control;
   bool ok=opt.OptimizeTrajectory_lbfgs(starts[i],ends[i],inner[i],ts,control,true);
   status[i*2]=opt.last_result;status[i*2+1]+=opt.evaluations();
   // Intermediate peer sweeps are candidates, not flight authorization.
   // A collision on one iterate must not prevent the other peers optimizing.
   // Actual acceptance checks the FINAL fleet over its WHOLE time horizon.
   if(!ok && opt.last_result<0 && opt.last_result!=lbfgs::LBFGSERR_MAXIMUMITERATION && opt.last_result!=lbfgs::LBFGSERR_ROUNDING_ERROR)return -2;
   peers[i].traj=opt.getMinJerkOptPtr()->getTraj();peers[i].duration=peers[i].traj.getTotalDuration();
  }
  for(int i=0;i<fleet;++i){auto& t=peers[i].traj;
   for(int j=0;j<pieces;++j){output_times[i*pieces+j]=t[j].getDuration();auto c=t[j].getCoeffMat();
    for(int a=0;a<3;++a)for(int b=0;b<6;++b)output_coeffs[((i*pieces+j)*3+a)*6+b]=c(a,b);}}
  return 0;
 }catch(...){return -3;}
}

// Test hook for auditing upstream graph gradient against its actual objective.
extern "C" int swarmformation_graph(int n,const double* desired,const double* actual,double* cost,double* grad) {
 if(n<3||n>5)return -1;std::vector<Eigen::Vector3d> d,a;
 for(int i=0;i<n;++i){d.push_back(Eigen::Map<const Eigen::Vector3d>(desired+3*i));a.push_back(Eigen::Map<const Eigen::Vector3d>(actual+3*i));}
 SwarmGraph g;g.setDesiredForm(d);g.updateGraph(a);g.calcFNorm2(*cost);
 for(int i=0;i<n;++i){Eigen::Map<Eigen::Vector3d> out(grad+3*i);out=g.getGrad(i);}
 return 0;
}
