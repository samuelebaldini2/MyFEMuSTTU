#pragma once

// Native full-precision checkpoint adapter for ex46's generated dyadic box.
// Files contain logical cells and canonical tensor-node values, never MPI
// numbering or a serialized solver matrix. Restore uses bounded file batches.
#include "RestartCheckpointCore.hpp"
#include "MultiLevelSolution.hpp"
#include "NumericVector.hpp"
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace ex46_restart {

struct Fields {
  std::string psiName = "Psi";
  std::vector<std::string> velocityNames;
  std::vector<std::string> pressureNames;
};

namespace fem_detail {

typedef std::vector<unsigned char> Bytes;
static const std::size_t chunkBytes = 1024u * 1024u;
static const unsigned batchRecords = 512u;

inline int Rank() { int rank=0; MPI_Comm_rank(MPI_COMM_WORLD,&rank); return rank; }
inline int Size() { int size=1; MPI_Comm_size(MPI_COMM_WORLD,&size); return size; }

// The callback is local-only; all ranks report failures before the next MPI
// stage. This also prevents a file-system error from stranding other ranks.
template<class F> inline void Stage(const char* name,F callback) {
  const int rank=Rank();
  std::string message;
  int failed=0;
  try { callback(); }
  catch(const std::exception& error) { failed=1; message=error.what(); }
  catch(...) { failed=1; message="Unknown exception"; }
  const int candidate=failed ? rank : std::numeric_limits<int>::max();
  int first=0;
  MPI_Allreduce(&candidate,&first,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
  if(first==std::numeric_limits<int>::max()) return;
  unsigned long long length=rank==first ? message.size() : 0u;
  MPI_Bcast(&length,1,MPI_UNSIGNED_LONG_LONG,first,MPI_COMM_WORLD);
  message.resize(static_cast<std::size_t>(length));
  for(std::size_t at=0;at<message.size();at+=chunkBytes)
    MPI_Bcast(&message[at],static_cast<int>(std::min(chunkBytes,message.size()-at)),
              MPI_CHAR,first,MPI_COMM_WORLD);
  throw std::runtime_error(std::string("ex46 checkpoint ")+name+": "+message);
}

template<class T> inline void Put(Bytes& bytes,const T& value) {
  const unsigned char* first=reinterpret_cast<const unsigned char*>(&value);
  bytes.insert(bytes.end(),first,first+sizeof(T));
}
template<class T> inline T Get(const Bytes& bytes,std::size_t& at) {
  if(at>bytes.size() || bytes.size()-at<sizeof(T))
    throw std::runtime_error("Truncated internal checkpoint MPI packet");
  T value;
  std::memcpy(&value,bytes.data()+at,sizeof(T));
  at+=sizeof(T);
  return value;
}
inline void Broadcast(Bytes& bytes,int source) {
  unsigned long long length=Rank()==source ? bytes.size() : 0u;
  MPI_Bcast(&length,1,MPI_UNSIGNED_LONG_LONG,source,MPI_COMM_WORLD);
  Stage("MPI buffer allocation",[&](){
    if(length>std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("Checkpoint MPI packet exceeds addressable memory");
    bytes.resize(static_cast<std::size_t>(length));
  });
  for(std::size_t at=0;at<bytes.size();at+=chunkBytes)
    MPI_Bcast(bytes.data()+at,static_cast<int>(std::min(chunkBytes,bytes.size()-at)),
              MPI_BYTE,source,MPI_COMM_WORLD);
}
inline bool SameDouble(double a,double b) {
  return std::memcmp(&a,&b,sizeof(double))==0;
}

inline std::string Join(const std::string& directory,const std::string& name) {
  if(directory.empty()) throw std::invalid_argument("Empty checkpoint directory");
  return directory+(directory.back()=='/' ? "" : "/")+name;
}
inline std::string ParentDirectory(const std::string& path) {
  const std::size_t slash=path.find_last_of('/');
  return slash==std::string::npos ? "." : slash==0u ? "/" : path.substr(0,slash);
}
inline void SyncPath(const std::string& path,bool directory);
inline void MakeParents(const std::string& path) {
  if(path.empty()) throw std::invalid_argument("Empty checkpoint root");
  for(std::size_t end=1;end<=path.size();++end) {
    if(end!=path.size() && path[end]!='/') continue;
    const std::string prefix=path.substr(0,end);
    if(prefix.empty() || prefix=="/") continue;
    const bool created=::mkdir(prefix.c_str(),0755)==0;
    if(!created && errno!=EEXIST)
      throw std::runtime_error("Cannot create "+prefix+": "+std::strerror(errno));
    struct stat status;
    if(::stat(prefix.c_str(),&status)!=0 || !S_ISDIR(status.st_mode))
      throw std::runtime_error("Checkpoint path is not a directory: "+prefix);
    if(created) SyncPath(ParentDirectory(prefix),true);
  }
}
inline void SyncPath(const std::string& path,bool directory=false) {
  int flags=O_RDONLY;
#ifdef O_DIRECTORY
  if(directory) flags|=O_DIRECTORY;
#else
  (void)directory;
#endif
  const int fd=::open(path.c_str(),flags);
  if(fd<0) throw std::runtime_error("Cannot open checkpoint for synchronization: "+path);
  const int result=::fsync(fd);
  const int saved=errno;
  ::close(fd);
  if(result!=0) throw std::runtime_error("Cannot synchronize "+path+": "+std::strerror(saved));
}
inline void Publish(const std::string& temporary,const std::string& final) {
  SyncPath(temporary);
  if(::rename(temporary.c_str(),final.c_str())!=0)
    throw std::runtime_error("Cannot publish checkpoint file "+final+": "+std::strerror(errno));
}

inline void PutRecord(Bytes& bytes,const CellRecord& record) {
  Put(bytes,record.meshLevel); Put(bytes,record.key.nativeLevel);
  for(unsigned d=0;d<3;++d) Put(bytes,record.key.index[d]);
  Put(bytes,static_cast<unsigned>(record.values.size()));
  for(double value:record.values) Put(bytes,value);
}
inline CellRecord GetRecord(const Bytes& bytes,std::size_t& at) {
  CellRecord record;
  record.meshLevel=Get<unsigned>(bytes,at);
  record.key.nativeLevel=Get<unsigned>(bytes,at);
  for(unsigned d=0;d<3;++d) record.key.index[d]=Get<std::uint64_t>(bytes,at);
  const unsigned count=Get<unsigned>(bytes,at);
  if(count>(bytes.size()-at)/sizeof(double))
    throw std::runtime_error("Invalid internal checkpoint field count");
  record.values.resize(count);
  for(double& value:record.values) value=Get<double>(bytes,at);
  return record;
}

// Every saved part is read once per pass, by one reader, and broadcast in
// bounded batches. Ranks keep only their matching local cells. Replaying a
// hierarchy uses multiple passes; it never replicates all solution values.
template<class F> inline void VisitRecords(const Metadata& metadata,
    const std::string& directory,F callback) {
  const int rank=Rank(),size=Size();
  for(std::size_t part=0;part<metadata.parts.size();++part) {
    const int reader=static_cast<int>(part%static_cast<std::size_t>(size));
    std::unique_ptr<std::ifstream> file;
    std::unique_ptr<PartReader> input;
    Stage("part opening",[&](){
      if(rank!=reader) return;
      file.reset(new std::ifstream(Join(directory,metadata.parts[part].name).c_str(),std::ios::binary));
      if(!*file) throw std::runtime_error("Cannot open "+metadata.parts[part].name);
      input.reset(new PartReader(*file,metadata.grid,metadata.parts[part]));
    });
    bool finished=false;
    while(!finished) {
      Bytes packet;
      Stage("part reading",[&](){
        if(rank!=reader) return;
        unsigned count=0;
        Put(packet,count);
        CellRecord record;
        for(;count<batchRecords;++count) {
          if(!input->Next(record)) break;
          PutRecord(packet,record);
        }
        std::memcpy(packet.data(),&count,sizeof(count));
      });
      Broadcast(packet,reader);
      Stage("part consumption",[&](){
        std::size_t at=0;
        const unsigned count=Get<unsigned>(packet,at);
        finished=count<batchRecords;
        for(unsigned i=0;i<count;++i) callback(GetRecord(packet,at));
        if(at!=packet.size()) throw std::runtime_error("Extra internal checkpoint packet data");
      });
    }
  }
}

inline unsigned TensorSize(unsigned dimension,unsigned order) {
  unsigned count=1;
  for(unsigned d=0;d<dimension;++d) count*=order+1u;
  return count;
}

struct LocalCell {
  unsigned element=0;
  CellKey key;
  // local FEM node number -> canonical tensor node number (x fastest).
  std::vector<unsigned> q2Slots,q1Slots;
};
typedef std::map<CellKey,LocalCell> CellMap;

inline LocalCell DescribeCell(femus::Mesh& mesh,unsigned element,const GridSpec& grid) {
  LocalCell cell; cell.element=element;
  cell.key.nativeLevel=mesh.el->GetElementLevel(element);
  const unsigned dim=grid.dimension,nq=TensorSize(dim,2),np=TensorSize(dim,1);
  if(mesh.GetDimension()!=dim || mesh.GetElementDofNumber(element,2)!=nq ||
     mesh.GetElementDofNumber(element,0)!=np)
    throw std::runtime_error("Checkpoint supports generated QUAD9/HEX27 Q2/Q1 cells");
  std::vector<std::array<double,3> > coordinates(nq);
  std::array<long double,3> lower={{0.,0.,0.}},upper={{0.,0.,0.}},width={{0.,0.,0.}},tolerance={{0.,0.,0.}};
  for(unsigned d=0;d<dim;++d) {
    lower[d]=std::numeric_limits<long double>::infinity();
    upper[d]=-lower[d];
  }
  for(unsigned i=0;i<nq;++i) {
    const unsigned dof=mesh.GetSolutionDof(i,element,2);
    for(unsigned d=0;d<dim;++d) {
      const double x=(*mesh._topology->_Sol[d])(dof);
      if(!std::isfinite(x)) throw std::runtime_error("Nonfinite checkpoint mesh coordinate");
      coordinates[i][d]=x;
      lower[d]=std::min(lower[d],static_cast<long double>(x));
      upper[d]=std::max(upper[d],static_cast<long double>(x));
    }
  }
  for(unsigned d=0;d<dim;++d) {
    const long double origin=grid.minimum[d],extent=static_cast<long double>(grid.maximum[d])-origin;
    const long double count=std::ldexp(static_cast<long double>(grid.baseCells[d]),cell.key.nativeLevel);
    if(!std::isfinite(count) || count>std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("Checkpoint dyadic lattice exceeds uint64 representation");
    width[d]=extent/count;
    tolerance[d]=128.L*std::numeric_limits<double>::epsilon()*
        std::max(std::max(std::abs(origin),std::abs(static_cast<long double>(grid.maximum[d]))),extent);
    if(!(width[d]>8.L*tolerance[d]))
      throw std::runtime_error("Checkpoint cell lattice is not distinguishable at coordinate precision");
    const long double logical=std::round((lower[d]-origin)/width[d]);
    if(logical<0. || logical>=count)
      throw std::runtime_error("Checkpoint cell lies outside the original box lattice");
    cell.key.index[d]=static_cast<std::uint64_t>(logical);
    const long double expected=origin+logical*width[d];
    if(std::abs(lower[d]-expected)>tolerance[d] ||
       std::abs(upper[d]-(expected+width[d]))>tolerance[d])
      throw std::runtime_error("Checkpoint cell is not an original dyadic box cell");
    lower[d]=expected;
  }
  ValidateKey(grid,cell.key);
  cell.q2Slots.resize(nq); cell.q1Slots.resize(np);
  std::vector<bool> seenQ2(nq,false),seenQ1(np,false);
  for(unsigned i=0;i<nq;++i) {
    unsigned slot=0,multiplier=1,corner=0,cornerMultiplier=1;
    for(unsigned d=0;d<dim;++d) {
      const long double logical=std::round(2.L*(coordinates[i][d]-lower[d])/width[d]);
      if(logical<0. || logical>2. ||
         std::abs(coordinates[i][d]-(lower[d]+logical*width[d]/2.L))>tolerance[d])
        throw std::runtime_error("Unexpected Q2 tensor-node location in checkpoint mesh");
      const unsigned node=static_cast<unsigned>(logical);
      slot+=multiplier*node; multiplier*=3u;
      if(i<np) {
        if(node==1u) throw std::runtime_error("Q1 pressure nodes do not coincide with cell vertices");
        corner+=cornerMultiplier*(node/2u); cornerMultiplier*=2u;
      }
    }
    if(seenQ2.at(slot)) throw std::runtime_error("Duplicate Q2 tensor-node location");
    seenQ2[slot]=true;cell.q2Slots[i]=slot;
    if(i<np) {
      if(seenQ1.at(corner)) throw std::runtime_error("Duplicate Q1 tensor-node location");
      seenQ1[corner]=true;cell.q1Slots[i]=corner;
    }
  }
  return cell;
}

inline CellMap LocalCells(femus::Mesh& mesh,const GridSpec& grid) {
  CellMap cells;
  const unsigned rank=mesh.processor_id();
  for(unsigned e=mesh._elementOffset[rank];e<mesh._elementOffset[rank+1u];++e) {
    LocalCell cell=DescribeCell(mesh,e,grid);
    if(!cells.insert(std::make_pair(cell.key,cell)).second)
      throw std::runtime_error("Duplicate logical cell in local checkpoint mesh");
  }
  return cells;
}

inline void VerifyLevel(femus::MultiLevelMesh& hierarchy,const Metadata& metadata,
    const std::string& directory,unsigned level) {
  CellMap cells;
  std::map<CellKey,unsigned> found;
  Stage("mesh identity",[&](){
    cells=LocalCells(*hierarchy.GetLevel(level),metadata.grid);
    for(const auto& cell:cells) found[cell.first]=0u;
  });
  unsigned long long expected=0,localMatched=0;
  VisitRecords(metadata,directory,[&](const CellRecord& record){
    if(record.meshLevel!=level) return;
    ++expected;
    const auto position=found.find(record.key);
    if(position!=found.end()) {
      if(++position->second!=1u) throw std::runtime_error("Duplicate saved logical cell");
      ++localMatched;
    }
  });
  unsigned long long matched=0;
  MPI_Allreduce(&localMatched,&matched,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  Stage("mesh verification",[&](){
    for(const auto& cell:found)
      if(cell.second!=1u) throw std::runtime_error("Reconstructed mesh has a cell absent from the checkpoint");
    if(matched!=expected)
      throw std::runtime_error("Checkpoint and reconstructed global cell sets differ");
  });
}

struct FieldSpec {
  unsigned level=0,index=0,type=0;
};
inline std::vector<FieldSpec> Specifications(femus::MultiLevelSolution& solution,
    const GridSpec& grid,const Fields& fields) {
  if(fields.velocityNames.size()!=grid.dimension || fields.pressureNames.size()!=2u)
    throw std::invalid_argument("Checkpoint field names require all velocity components and both pressures");
  std::vector<FieldSpec> result;
  const auto append=[&](const std::string& name,unsigned level,unsigned type) {
    FieldSpec spec;spec.level=level;spec.type=type;spec.index=solution.GetIndex(name.c_str());
    if(solution.GetSolutionType(spec.index)!=type)
      throw std::runtime_error("Checkpoint field finite-element type mismatch: "+name);
    for(const FieldSpec& previous:result)
      if(previous.index==spec.index) throw std::invalid_argument("Duplicate checkpoint field name");
    result.push_back(spec);
  };
  append(fields.psiName,grid.levelF,2u);
  for(const std::string& name:fields.velocityNames) append(name,grid.levelC,2u);
  for(const std::string& name:fields.pressureNames) append(name,grid.levelC,0u);
  return result;
}

inline void InsertValue(std::map<unsigned,double>& values,unsigned dof,double value) {
  if(!std::isfinite(value)) throw std::runtime_error("Nonfinite checkpoint field value");
  const auto inserted=values.insert(std::make_pair(dof,value));
  if(!inserted.second && !SameDouble(inserted.first->second,value))
    throw std::runtime_error("Inconsistent shared-node values in checkpoint");
}

// Collect restored values at their actual owners. A DOF owner is allowed to
// own none of its incident elements after selective-level repartitioning.
inline void AssignOwners(femus::MultiLevelSolution& solution,
    const std::vector<FieldSpec>& fields,const std::vector<std::map<unsigned,double> >& local) {
  const int rank=Rank(),size=Size();
  std::vector<Bytes> outgoing(static_cast<std::size_t>(size));
  std::vector<std::map<unsigned,double> > owned(fields.size());
  Stage("field owner packets",[&](){
    for(std::size_t f=0;f<fields.size();++f) {
      femus::Mesh& mesh=*solution.GetMultilevelMesh()->GetLevel(fields[f].level);
      const auto& offsets=mesh._dofOffset[fields[f].type];
      if(offsets.size()!=static_cast<std::size_t>(size)+1u)
        throw std::runtime_error("Checkpoint mesh ownership has the wrong MPI size");
      for(const auto& value:local[f]) {
        if(value.first>=offsets.back()) throw std::runtime_error("Invalid restored field DOF");
        const std::size_t owner=static_cast<std::size_t>(std::upper_bound(offsets.begin(),offsets.end(),value.first)-offsets.begin()-1);
        Put(outgoing[owner],static_cast<std::uint64_t>(f));
        Put(outgoing[owner],static_cast<std::uint64_t>(value.first));
        Put(outgoing[owner],value.second);
      }
    }
  });
  const std::size_t recordBytes=2u*sizeof(std::uint64_t)+sizeof(double);
  const std::size_t exchangeChunk=(chunkBytes/recordBytes)*recordBytes;
  for(int turn=0;turn<size;++turn) {
    const int destination=(rank+turn)%size,source=(rank-turn+size)%size;
    unsigned long long sent=outgoing[destination].size(),received=0u;
    MPI_Sendrecv(&sent,1,MPI_UNSIGNED_LONG_LONG,destination,28401,
                 &received,1,MPI_UNSIGNED_LONG_LONG,source,28401,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    const unsigned long long length=std::max(sent,received);
    unsigned long long rounds=length/exchangeChunk+(length%exchangeChunk!=0u),allRounds=0;
    MPI_Allreduce(&rounds,&allRounds,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
    for(unsigned long long round=0;round<allRounds;++round) {
      const unsigned long long at=round*exchangeChunk;
      const int ns=at<sent ? static_cast<int>(std::min<unsigned long long>(exchangeChunk,sent-at)) : 0;
      const int nr=at<received ? static_cast<int>(std::min<unsigned long long>(exchangeChunk,received-at)) : 0;
      Bytes incoming;
      Stage("field owner receive allocation",[&](){incoming.resize(static_cast<std::size_t>(nr));});
      MPI_Sendrecv(ns ? outgoing[destination].data()+static_cast<std::size_t>(at) : nullptr,ns,MPI_BYTE,destination,28402,
                   nr ? incoming.data() : nullptr,nr,MPI_BYTE,source,28402,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
      Stage("field owner validation",[&](){
        std::size_t position=0;
        while(position<incoming.size()) {
          const std::uint64_t f=Get<std::uint64_t>(incoming,position),raw=Get<std::uint64_t>(incoming,position);
          const double value=Get<double>(incoming,position);
          if(f>=fields.size() || raw>std::numeric_limits<unsigned>::max())
            throw std::runtime_error("Invalid field owner record");
          femus::Mesh& mesh=*solution.GetMultilevelMesh()->GetLevel(fields[f].level);
          const auto& offsets=mesh._dofOffset[fields[f].type];
          if(raw<offsets[rank] || raw>=offsets[rank+1])
            throw std::runtime_error("Checkpoint field sent to the wrong DOF owner");
          InsertValue(owned[f],static_cast<unsigned>(raw),value);
        }
      });
    }
  }
  Stage("field owner coverage",[&](){
    for(std::size_t f=0;f<fields.size();++f) {
      femus::Mesh& mesh=*solution.GetMultilevelMesh()->GetLevel(fields[f].level);
      const auto& offsets=mesh._dofOffset[fields[f].type];
      if(owned[f].size()!=static_cast<std::size_t>(offsets[rank+1]-offsets[rank]))
        throw std::runtime_error("Checkpoint does not cover every owned native field DOF");
    }
  });
  for(std::size_t f=0;f<fields.size();++f) {
    auto& vector=*solution.GetSolutionLevel(fields[f].level)->_Sol[fields[f].index];
    Stage("field assignment",[&](){for(const auto& value:owned[f]) vector.set(value.first,value.second);});
    vector.close();
  }
}

} // namespace fem_detail

inline Metadata ReadCheckpoint(const std::string& directory) {
  using namespace fem_detail;
  Bytes bytes;
  Stage("manifest opening",[&](){
    if(Rank()!=0) return;
    std::ifstream input(Join(directory,"manifest.chk").c_str(),std::ios::binary);
    if(!input) throw std::runtime_error("No completed checkpoint manifest in "+directory);
    const Metadata metadata=ReadMetadata(input);
    std::ostringstream output(std::ios::binary);
    WriteMetadata(output,metadata);
    const std::string contents=output.str();bytes.assign(contents.begin(),contents.end());
  });
  Broadcast(bytes,0);
  Metadata metadata;
  Stage("manifest decoding",[&](){
    const std::string contents(bytes.begin(),bytes.end());
    std::istringstream input(contents,std::ios::binary);
    metadata=ReadMetadata(input);
  });
  return metadata;
}

inline std::string CreateRunDirectory(const std::string& root,const std::string& prefix) {
  using namespace fem_detail;
  Bytes bytes;
  Stage("run directory creation",[&](){
    if(Rank()!=0) return;
    if(prefix.empty() || prefix.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")!=std::string::npos)
      throw std::invalid_argument("Invalid checkpoint run prefix");
    MakeParents(root);
    const long long ticks=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    std::ostringstream name;name<<prefix<<'-'<<ticks<<'-'<<static_cast<long long>(::getpid());
    const std::string directory=Join(root,name.str());
    if(::mkdir(directory.c_str(),0755)!=0)
      throw std::runtime_error("Cannot create unique checkpoint run directory: "+directory);
    SyncPath(root,true);
    bytes.assign(directory.begin(),directory.end());
  });
  Broadcast(bytes,0);
  return std::string(bytes.begin(),bytes.end());
}

inline std::string StepDirectory(const std::string& run,std::uint64_t step) {
  std::ostringstream name;name<<"step-"<<std::setfill('0')<<std::setw(10)<<step;
  return fem_detail::Join(run,name.str());
}

inline void WriteCheckpoint(femus::MultiLevelSolution& solution,Metadata metadata,
    const std::string& directory,const Fields& fields) {
  using namespace fem_detail;
  const int rank=Rank(),size=Size();
  std::vector<FieldSpec> specifications;
  Bytes configuration,rootConfiguration;
  Stage("write configuration",[&](){
    ValidateGrid(metadata.grid);
    if(solution.GetMultilevelMesh()->GetNumberOfLevels()!=metadata.grid.levelF+1u)
      throw std::runtime_error("Checkpoint hierarchy level count mismatch");
    specifications=Specifications(solution,metadata.grid,fields);
    Put(configuration,metadata.grid.dimension);Put(configuration,metadata.grid.levelC);
    Put(configuration,metadata.grid.levelF);Put(configuration,metadata.grid.uniformLevels);
    for(unsigned value:metadata.grid.baseCells)Put(configuration,value);
    for(unsigned d=0;d<3;++d){Put(configuration,metadata.grid.minimum[d]);Put(configuration,metadata.grid.maximum[d]);}
    const auto text=[&](const std::string& value){
      Put(configuration,static_cast<std::uint64_t>(value.size()));
      configuration.insert(configuration.end(),value.begin(),value.end());
    };
    Put(configuration,static_cast<std::uint64_t>(metadata.attributes.size()));
    for(const auto& attribute:metadata.attributes){text(attribute.first);text(attribute.second);}
    text(fields.psiName);
    for(const auto& name:fields.velocityNames)text(name);
    for(const auto& name:fields.pressureNames)text(name);
    if(rank==0)rootConfiguration=configuration;
  });
  Broadcast(rootConfiguration,0);
  Stage("write configuration agreement",[&](){
    if(configuration!=rootConfiguration)
      throw std::runtime_error("Checkpoint settings or application state differ between MPI ranks");
  });
  // Element records include ghost-node values. Synchronize each native field
  // collectively before reading it, even if the caller has already closed it.
  for(const FieldSpec& field:specifications)
    solution.GetSolutionLevel(field.level)->_Sol[field.index]->close();
  Stage("checkpoint directory creation",[&](){
    if(rank!=0) return;
    if(::mkdir(directory.c_str(),0755)!=0)
      throw std::runtime_error("Checkpoint directory must be new: "+directory+": "+std::strerror(errno));
    SyncPath(ParentDirectory(directory),true);
  });
  FileInfo own;
  own.name=PartName(static_cast<unsigned>(rank));
  Stage("part writing",[&](){
    const std::string final=Join(directory,own.name),temporary=final+".tmp";
    std::ofstream file(temporary.c_str(),std::ios::binary|std::ios::trunc);
    if(!file) throw std::runtime_error("Cannot create checkpoint part "+temporary);
    PartWriter output(file,metadata.grid);
    for(unsigned level=0;level<=metadata.grid.levelF;++level) {
      femus::Mesh& mesh=*solution.GetMultilevelMesh()->GetLevel(level);
      const CellMap cells=LocalCells(mesh,metadata.grid);
      for(const auto& entry:cells) {
        const LocalCell& cell=entry.second;
        CellRecord record;record.meshLevel=level;record.key=cell.key;
        for(const FieldSpec& field:specifications) if(field.level==level) {
          const auto& slots=field.type==2u ? cell.q2Slots : cell.q1Slots;
          const std::size_t offset=record.values.size();record.values.resize(offset+slots.size());
          const auto& vector=*solution.GetSolutionLevel(level)->_Sol[field.index];
          for(unsigned i=0;i<slots.size();++i)
            record.values[offset+slots[i]]=vector(mesh.GetSolutionDof(i,cell.element,field.type));
        }
        output.Write(record);
      }
    }
    const std::string name=own.name;own=output.Finish();own.name=name;
    file.flush();if(!file) throw std::runtime_error("Checkpoint part flush failed");
    file.close();if(file.fail()) throw std::runtime_error("Checkpoint part close failed");
    Publish(temporary,final);
  });
  const unsigned long long local[3]={own.records,own.bytes,own.checksum};
  std::vector<unsigned long long> summaries;
  Stage("part summary allocation",[&](){if(rank==0)summaries.resize(static_cast<std::size_t>(size)*3u);});
  MPI_Gather(local,3,MPI_UNSIGNED_LONG_LONG,rank==0?summaries.data():nullptr,3,
             MPI_UNSIGNED_LONG_LONG,0,MPI_COMM_WORLD);
  Stage("manifest publication",[&](){
    if(rank!=0) return;
    // Make all part renames durable before publishing a completion marker.
    SyncPath(directory,true);
    metadata.parts.resize(static_cast<std::size_t>(size));
    for(int part=0;part<size;++part) {
      FileInfo& info=metadata.parts[part];info.name=PartName(static_cast<unsigned>(part));
      info.records=summaries[3u*part];info.bytes=summaries[3u*part+1u];info.checksum=summaries[3u*part+2u];
    }
    const std::string final=Join(directory,"manifest.chk"),temporary=final+".tmp";
    std::ofstream output(temporary.c_str(),std::ios::binary|std::ios::trunc);
    if(!output) throw std::runtime_error("Cannot create checkpoint manifest");
    WriteMetadata(output,metadata);output.flush();
    if(!output) throw std::runtime_error("Checkpoint manifest flush failed");
    output.close();if(output.fail()) throw std::runtime_error("Checkpoint manifest close failed");
    Publish(temporary,final);SyncPath(directory,true);
  });
}

inline void RestoreHierarchy(femus::MultiLevelMesh& hierarchy,const Metadata& metadata,
    const std::string& directory) {
  using namespace fem_detail;
  Stage("restore hierarchy configuration",[&](){
    if(hierarchy.GetNumberOfLevels()!=metadata.grid.uniformLevels ||
       metadata.grid.uniformLevels==0u || metadata.grid.uniformLevels>metadata.grid.levelF+1u)
      throw std::runtime_error("Restart requires the original uniform base hierarchy");
  });
  for(unsigned level=0;level<hierarchy.GetNumberOfLevels();++level)
    VerifyLevel(hierarchy,metadata,directory,level);
  while(hierarchy.GetNumberOfLevels()<=metadata.grid.levelF) {
    const unsigned coarseLevel=hierarchy.GetNumberOfLevels()-1u,targetLevel=coarseLevel+1u;
    femus::Mesh& mesh=*hierarchy.GetLevel(coarseLevel);
    CellMap cells;
    struct Family { unsigned direct=0,children=0,mask=0; };
    std::map<CellKey,Family> families;
    Stage("refinement parent keys",[&](){
      cells=LocalCells(mesh,metadata.grid);
      for(const auto& cell:cells) families[cell.first]=Family();
    });
    unsigned long long expected=0,localMatched=0;
    VisitRecords(metadata,directory,[&](const CellRecord& record){
      if(record.meshLevel!=targetLevel) return;
      ++expected;
      auto found=families.find(record.key);
      if(found!=families.end()) {
        if(++found->second.direct!=1u) throw std::runtime_error("Duplicate unrefined checkpoint cell");
        ++localMatched;return;
      }
      if(record.key.nativeLevel==0u) return;
      found=families.find(Parent(record.key));
      if(found==families.end()) return;
      unsigned child=0;
      for(unsigned d=0;d<metadata.grid.dimension;++d)child|=static_cast<unsigned>(record.key.index[d]&1u)<<d;
      const unsigned bit=1u<<child;
      if(found->second.mask&bit) throw std::runtime_error("Duplicate checkpoint refinement child");
      found->second.mask|=bit;++found->second.children;++localMatched;
    });
    unsigned long long matched=0,localRefined=0,globalRefined=0;
    MPI_Allreduce(&localMatched,&matched,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    auto& flags=*mesh._topology->_Sol[mesh.GetAmrIndex()];
    flags.zero();
    Stage("refinement flags",[&](){
      if(matched!=expected) throw std::runtime_error("Saved next-level cells do not match the current hierarchy");
      const unsigned children=1u<<metadata.grid.dimension,fullMask=(1u<<children)-1u;
      for(const auto& cell:cells) {
        const Family& family=families.at(cell.first);
        if(family.direct==1u && family.children==0u) flags.set(cell.second.element,0.);
        else if(family.direct==0u && family.children==children && family.mask==fullMask) {
          flags.set(cell.second.element,1.);++localRefined;
        } else throw std::runtime_error("Checkpoint does not contain a complete dyadic refinement family");
      }
    });
    flags.close();
    MPI_Allreduce(&localRefined,&globalRefined,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
    Stage("refinement count",[&](){
      if(globalRefined>std::numeric_limits<unsigned>::max())
        throw std::overflow_error("Native FEMuS refinement count exceeds unsigned representation");
      mesh.el->SetRefinedElementNumber(static_cast<unsigned>(globalRefined));
    });
    hierarchy.AddAMRMeshLevel(true);
    VerifyLevel(hierarchy,metadata,directory,targetLevel);
  }
}

inline void RestoreFields(femus::MultiLevelSolution& solution,const Metadata& metadata,
    const std::string& directory,const Fields& fields) {
  using namespace fem_detail;
  std::vector<FieldSpec> specifications;
  std::map<unsigned,CellMap> cells;
  std::map<unsigned,std::map<CellKey,unsigned> > seen;
  Stage("restore field configuration",[&](){
    if(solution.GetMultilevelMesh()->GetNumberOfLevels()!=metadata.grid.levelF+1u)
      throw std::runtime_error("Restore fields requires the complete saved mesh hierarchy");
    specifications=Specifications(solution,metadata.grid,fields);
    cells[metadata.grid.levelC]=LocalCells(*solution.GetMultilevelMesh()->GetLevel(metadata.grid.levelC),metadata.grid);
    if(metadata.grid.levelF!=metadata.grid.levelC)
      cells[metadata.grid.levelF]=LocalCells(*solution.GetMultilevelMesh()->GetLevel(metadata.grid.levelF),metadata.grid);
    for(const auto& level:cells)for(const auto& cell:level.second)seen[level.first][cell.first]=0u;
  });
  std::vector<std::map<unsigned,double> > values(specifications.size());
  VisitRecords(metadata,directory,[&](const CellRecord& record){
    const auto level=cells.find(record.meshLevel);
    if(level==cells.end()) return;
    const auto found=level->second.find(record.key);
    if(found==level->second.end()) return;
    if(++seen[record.meshLevel][record.key]!=1u) throw std::runtime_error("Duplicate checkpoint field cell");
    const LocalCell& cell=found->second;
    femus::Mesh& mesh=*solution.GetMultilevelMesh()->GetLevel(record.meshLevel);
    std::size_t offset=0;
    for(std::size_t f=0;f<specifications.size();++f) {
      const FieldSpec& field=specifications[f];
      if(field.level!=record.meshLevel) continue;
      const auto& slots=field.type==2u ? cell.q2Slots : cell.q1Slots;
      if(record.values.size()-std::min(offset,record.values.size())<slots.size())
        throw std::runtime_error("Checkpoint field record has insufficient values");
      for(unsigned i=0;i<slots.size();++i)
        InsertValue(values[f],mesh.GetSolutionDof(i,cell.element,field.type),record.values[offset+slots[i]]);
      offset+=slots.size();
    }
    if(offset!=record.values.size()) throw std::runtime_error("Checkpoint field record has extra values");
  });
  Stage("field cell coverage",[&](){
    for(const auto& level:seen)for(const auto& cell:level.second)
      if(cell.second!=1u) throw std::runtime_error("Checkpoint is missing an owned field cell");
  });
  AssignOwners(solution,specifications,values);
}

} // namespace ex46_restart
