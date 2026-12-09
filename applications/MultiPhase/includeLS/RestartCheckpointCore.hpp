#pragma once

// Versioned ex46 checkpoint records. This header owns no MPI state or files:
// the adapter supplies streams and publishes the manifest only after all
// per-rank streams have closed successfully. Storage is linear in records;
// each physical payload contains only one fixed-size QUAD9/HEX27 element.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <istream>
#include <limits>
#include <locale>
#include <map>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ex46_restart {

static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559,
              "ex46 checkpoints require IEEE-754 binary64 doubles");

struct GridSpec {
  unsigned dimension=0, levelC=0, levelF=0, uniformLevels=0;
  std::array<unsigned,3> baseCells={{0,0,0}};
  std::array<double,3> minimum={{0.,0.,0.}}, maximum={{0.,0.,0.}};
};

struct CellKey {
  unsigned nativeLevel=0;
  std::array<std::uint64_t,3> index={{0,0,0}};
  bool operator<(const CellKey& other) const {
    return nativeLevel!=other.nativeLevel ? nativeLevel<other.nativeLevel : index<other.index;
  }
  bool operator==(const CellKey& other) const {
    return nativeLevel==other.nativeLevel && index==other.index;
  }
  bool operator!=(const CellKey& other) const { return !(*this==other); }
};

struct CellRecord {
  unsigned meshLevel=0;
  CellKey key;
  // Canonical tensor-node order, supplied by the FEM adapter:
  // at F: Psi(Q2); at C: U_d(Q2), then P1(Q1), P2(Q1).
  // When C==F, the record contains Psi followed by all flow fields.
  std::vector<double> values;
};

struct FileInfo {
  std::string name;
  std::uint64_t records=0, bytes=0, checksum=0;
};

struct Metadata {
  GridSpec grid;
  std::map<std::string,std::string> attributes;
  std::vector<FileInfo> parts;
};

inline std::uint64_t DoubleBits(double value) {
  std::uint64_t bits=0;
  std::memcpy(&bits,&value,sizeof(bits));
  return bits;
}

inline double DoubleFromBits(std::uint64_t bits) {
  double value=0.;
  std::memcpy(&value,&bits,sizeof(value));
  return value;
}

inline std::string Hex64(std::uint64_t value) {
  static const char digits[]="0123456789abcdef";
  std::string text(16,'0');
  for(unsigned i=0;i<16;++i) {
    text[15-i]=digits[value&15u];
    value>>=4;
  }
  return text;
}

inline unsigned HexDigit(char value) {
  if(value>='0' && value<='9') return static_cast<unsigned>(value-'0');
  if(value>='a' && value<='f') return static_cast<unsigned>(value-'a')+10u;
  if(value>='A' && value<='F') return static_cast<unsigned>(value-'A')+10u;
  throw std::runtime_error("Invalid hexadecimal checkpoint value");
}

inline std::uint64_t ParseHex64(const std::string& text) {
  if(text.size()!=16) throw std::runtime_error("Checkpoint binary64/checksum value requires 16 hexadecimal digits");
  std::uint64_t value=0;
  for(char c:text) value=(value<<4)|HexDigit(c);
  return value;
}

// Metadata can contain inactive diagnostic NaNs. Its caller validates their
// meaning; this codec preserves every bit, including signed zero and NaN data.
inline std::string EncodeDouble(double value) { return Hex64(DoubleBits(value)); }
inline double DecodeDouble(const std::string& text) { return DoubleFromBits(ParseHex64(text)); }

inline std::string FormatUnsigned(std::uint64_t value) {
  std::ostringstream out;out.imbue(std::locale::classic());out<<value;return out.str();
}

inline std::uint64_t ParseUnsigned(const std::string& text) {
  if(text.empty()) throw std::runtime_error("Empty unsigned checkpoint value");
  std::uint64_t value=0;
  for(char c:text) {
    if(c<'0' || c>'9') throw std::runtime_error("Invalid unsigned checkpoint value");
    const unsigned digit=static_cast<unsigned>(c-'0');
    if(value>(std::numeric_limits<std::uint64_t>::max()-digit)/10u)
      throw std::overflow_error("Unsigned checkpoint value overflows its representation");
    value=10u*value+digit;
  }
  return value;
}

inline unsigned ParseNativeUnsigned(const std::string& text) {
  const std::uint64_t value=ParseUnsigned(text);
  if(value>std::numeric_limits<unsigned>::max())
    throw std::overflow_error("Checkpoint value exceeds the native unsigned range");
  return static_cast<unsigned>(value);
}

inline std::string FormatDouble(double value) {
  if(!std::isfinite(value)) throw std::runtime_error("Nonfinite checkpoint physical value");
  std::ostringstream out;out.imbue(std::locale::classic());
  out<<std::setprecision(std::numeric_limits<double>::max_digits10)<<value;return out.str();
}

inline double ParseDouble(const std::string& text) {
  std::istringstream in(text);in.imbue(std::locale::classic());
  double value=0.;
  if(text.empty() || text.find_first_of(" \t\r\n")!=std::string::npos || !(in>>value) ||
     !std::isfinite(value) || in.peek()!=std::char_traits<char>::eof())
    throw std::runtime_error("Invalid finite checkpoint physical value");
  return value;
}

inline const std::string& RequireAttribute(const Metadata& metadata,const std::string& key) {
  const auto found=metadata.attributes.find(key);
  if(found==metadata.attributes.end()) throw std::runtime_error("Missing checkpoint attribute: "+key);
  return found->second;
}

inline bool SameGrid(const GridSpec& a,const GridSpec& b) {
  if(a.dimension!=b.dimension || a.levelC!=b.levelC || a.levelF!=b.levelF ||
     a.uniformLevels!=b.uniformLevels || a.baseCells!=b.baseCells) return false;
  for(unsigned d=0;d<3;++d)
    if(DoubleBits(a.minimum[d])!=DoubleBits(b.minimum[d]) ||
       DoubleBits(a.maximum[d])!=DoubleBits(b.maximum[d])) return false;
  return true;
}

inline void ValidateGrid(const GridSpec& grid) {
  if((grid.dimension!=2u && grid.dimension!=3u) || grid.levelC>grid.levelF ||
     grid.uniformLevels==0 || grid.uniformLevels-1u>grid.levelF)
    throw std::runtime_error("Invalid checkpoint grid levels or dimension");
  for(unsigned d=0;d<3;++d) {
    if(!std::isfinite(grid.minimum[d]) || !std::isfinite(grid.maximum[d]))
      throw std::runtime_error("Nonfinite checkpoint box coordinate");
    if(d>=grid.dimension) continue;
    if(grid.baseCells[d]==0 || !(grid.maximum[d]>grid.minimum[d]))
      throw std::runtime_error("Invalid checkpoint box extent or base-cell count");
    // This is the integer-key representation limit, not a component/DOF cap.
    if(grid.levelF>=64u || static_cast<std::uint64_t>(grid.baseCells[d])>
        (std::numeric_limits<std::uint64_t>::max()>>grid.levelF))
      throw std::overflow_error("Checkpoint dyadic lattice exceeds uint64 representation");
  }
}

inline void ValidateKey(const GridSpec& grid,const CellKey& key) {
  if(key.nativeLevel>grid.levelF || key.nativeLevel>=64u)
    throw std::runtime_error("Invalid checkpoint cell native level");
  for(unsigned d=0;d<3;++d) {
    if(d>=grid.dimension) {
      if(key.index[d]!=0) throw std::runtime_error("Nonzero unused checkpoint cell index");
    } else {
      if(static_cast<std::uint64_t>(grid.baseCells[d])>
         (std::numeric_limits<std::uint64_t>::max()>>key.nativeLevel))
        throw std::overflow_error("Checkpoint dyadic lattice exceeds uint64 representation");
      const std::uint64_t count=static_cast<std::uint64_t>(grid.baseCells[d])<<key.nativeLevel;
      if(key.index[d]>=count) throw std::runtime_error("Checkpoint cell lies outside the declared box");
    }
  }
}

inline CellKey Parent(const CellKey& key) {
  if(key.nativeLevel==0) throw std::runtime_error("A base checkpoint cell has no parent");
  CellKey parent=key;--parent.nativeLevel;
  for(unsigned d=0;d<3;++d) parent.index[d]>>=1;
  return parent;
}

inline unsigned Q1Nodes(const GridSpec& grid) {
  if(grid.dimension!=2u && grid.dimension!=3u) throw std::runtime_error("Invalid checkpoint tensor dimension");
  return 1u<<grid.dimension;
}
inline unsigned Q2Nodes(const GridSpec& grid) {
  if(grid.dimension!=2u && grid.dimension!=3u) throw std::runtime_error("Invalid checkpoint tensor dimension");
  return grid.dimension==2u ? 9u : 27u;
}

inline unsigned ValuesPerCell(const GridSpec& grid,unsigned meshLevel) {
  if(meshLevel>grid.levelF) throw std::runtime_error("Checkpoint record has an unavailable mesh level");
  unsigned count=meshLevel==grid.levelF ? Q2Nodes(grid) : 0u;
  if(meshLevel==grid.levelC) count+=grid.dimension*Q2Nodes(grid)+2u*Q1Nodes(grid);
  return count;
}

inline void ValidateRecord(const GridSpec& grid,const CellRecord& record) {
  ValidateKey(grid,record.key);
  if(record.key.nativeLevel>record.meshLevel || record.values.size()!=ValuesPerCell(grid,record.meshLevel))
    throw std::runtime_error("Checkpoint cell level or field layout mismatch");
  for(double value:record.values)
    if(!std::isfinite(value)) throw std::runtime_error("Nonfinite checkpoint field coefficient");
}

inline std::string PartName(unsigned rank) {
  std::ostringstream out;out.imbue(std::locale::classic());
  out<<"part-"<<std::setfill('0')<<std::setw(8)<<rank<<".bin";return out.str();
}

class Checksum {
 public:
  Checksum():value_(UINT64_C(14695981039346656037)) {}
  void Add(const void* data,std::size_t size) {
    const unsigned char* bytes=static_cast<const unsigned char*>(data);
    for(std::size_t i=0;i<size;++i) { value_^=bytes[i];value_*=UINT64_C(1099511628211); }
  }
  std::uint64_t Value() const { return value_; }
 private:
  std::uint64_t value_;
};

namespace checkpoint_detail {

inline std::uint64_t CheckedAdd(std::uint64_t a,std::uint64_t b) {
  if(b>std::numeric_limits<std::uint64_t>::max()-a)
    throw std::overflow_error("Checkpoint byte/record count overflow");
  return a+b;
}

class Output {
 public:
  explicit Output(std::ostream& stream):stream_(stream),bytes_(0) {}
  void Raw(const void* data,std::size_t size,bool hash=true) {
    bytes_=CheckedAdd(bytes_,size);
    stream_.write(static_cast<const char*>(data),static_cast<std::streamsize>(size));
    if(!stream_) throw std::runtime_error("Cannot write checkpoint stream");
    if(hash) checksum_.Add(data,size);
  }
  void Integer(std::uint64_t value,unsigned width,bool hash=true) {
    unsigned char bytes[8];
    for(unsigned i=0;i<width;++i) {bytes[i]=static_cast<unsigned char>(value&255u);value>>=8;}
    if(value) throw std::overflow_error("Checkpoint integer does not fit its wire representation");
    Raw(bytes,width,hash);
  }
  std::uint64_t Bytes() const { return bytes_; }
  std::uint64_t Hash() const { return checksum_.Value(); }
  void Flush() {stream_.flush();if(!stream_) throw std::runtime_error("Cannot flush checkpoint stream");}
 private:
  std::ostream& stream_;
  std::uint64_t bytes_;
  Checksum checksum_;
};

class Input {
 public:
  explicit Input(std::istream& stream):stream_(stream),bytes_(0) {}
  void Raw(void* data,std::size_t size,bool hash=true) {
    stream_.read(static_cast<char*>(data),static_cast<std::streamsize>(size));
    if(stream_.gcount()!=static_cast<std::streamsize>(size) || !stream_)
      throw std::runtime_error("Truncated or unreadable checkpoint stream");
    bytes_=CheckedAdd(bytes_,size);
    if(hash) checksum_.Add(data,size);
  }
  std::uint64_t Integer(unsigned width,bool hash=true) {
    unsigned char bytes[8];Raw(bytes,width,hash);std::uint64_t value=0;
    for(unsigned i=0;i<width;++i) value|=static_cast<std::uint64_t>(bytes[i])<<(8u*i);
    return value;
  }
  std::uint64_t Bytes() const { return bytes_; }
  std::uint64_t Hash() const { return checksum_.Value(); }
  void RequireEnd() {
    if(stream_.peek()!=std::char_traits<char>::eof() || stream_.bad())
      throw std::runtime_error("Unexpected trailing checkpoint data");
  }
 private:
  std::istream& stream_;
  std::uint64_t bytes_;
  Checksum checksum_;
};

inline void WriteGrid(Output& out,const GridSpec& grid) {
  out.Integer(grid.dimension,4);out.Integer(grid.levelC,4);out.Integer(grid.levelF,4);out.Integer(grid.uniformLevels,4);
  for(unsigned x:grid.baseCells) out.Integer(x,4);
  for(unsigned d=0;d<3;++d) {out.Integer(DoubleBits(grid.minimum[d]),8);out.Integer(DoubleBits(grid.maximum[d]),8);}
}

inline GridSpec ReadGrid(Input& in) {
  GridSpec grid;
  grid.dimension=static_cast<unsigned>(in.Integer(4));grid.levelC=static_cast<unsigned>(in.Integer(4));
  grid.levelF=static_cast<unsigned>(in.Integer(4));grid.uniformLevels=static_cast<unsigned>(in.Integer(4));
  for(unsigned& x:grid.baseCells) x=static_cast<unsigned>(in.Integer(4));
  for(unsigned d=0;d<3;++d) {grid.minimum[d]=DoubleFromBits(in.Integer(8));grid.maximum[d]=DoubleFromBits(in.Integer(8));}
  ValidateGrid(grid);return grid;
}

inline std::string EncodeText(const std::string& text) {
  if(text.empty()) return "-";
  if(text.size()>std::numeric_limits<std::size_t>::max()/2)
    throw std::length_error("Checkpoint metadata text is too large");
  static const char digits[]="0123456789abcdef";std::string hex;hex.reserve(2u*text.size());
  for(unsigned char c:text) {hex.push_back(digits[c>>4]);hex.push_back(digits[c&15u]);}
  return hex;
}

inline std::string DecodeText(const std::string& hex) {
  if(hex=="-") return std::string();
  if(hex.empty() || hex.size()%2u) throw std::runtime_error("Invalid checkpoint metadata text encoding");
  std::string text; text.reserve(hex.size()/2u);
  for(std::size_t i=0;i<hex.size();i+=2u) text.push_back(static_cast<char>((HexDigit(hex[i])<<4)|HexDigit(hex[i+1])));
  return text;
}

inline bool SafeFilename(const std::string& text) {
  if(text.empty() || text=="." || text=="..") return false;
  for(char c:text)
    if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='-'||c=='_'||c=='.')) return false;
  return true;
}

inline std::vector<std::string> Tokens(const std::string& text) {
  std::istringstream in(text);in.imbue(std::locale::classic());
  std::vector<std::string> tokens;std::string token;
  while(in>>token) tokens.push_back(token);
  return tokens;
}

inline std::string ReadLine(std::istream& in) {
  std::string line;
  if(!std::getline(in,line) || in.eof()) throw std::runtime_error("Truncated checkpoint manifest");
  return line;
}

inline void HashLine(Checksum& hash,const std::string& line) {
  hash.Add(line.data(),line.size());const char newline='\n';hash.Add(&newline,1);
}

} // namespace checkpoint_detail

class PartWriter {
 public:
  PartWriter(std::ostream& stream,const GridSpec& grid):out_(stream),grid_(grid),records_(0),finished_(false) {
    ValidateGrid(grid_);
    const char magic[8]={'E','X','4','6','P','A','R','T'};out_.Raw(magic,8);out_.Integer(1,4);
    checkpoint_detail::WriteGrid(out_,grid_);
  }
  void Write(const CellRecord& record) {
    if(finished_) throw std::runtime_error("Cannot append to a finished checkpoint part");
    ValidateRecord(grid_,record);
    const std::uint64_t next=checkpoint_detail::CheckedAdd(records_,1u);
    out_.Integer(1,1);out_.Integer(record.meshLevel,4);out_.Integer(record.key.nativeLevel,4);
    for(std::uint64_t index:record.key.index) out_.Integer(index,8);
    for(double value:record.values) out_.Integer(DoubleBits(value),8);
    records_=next;
  }
  FileInfo Finish() {
    if(!finished_) {
      out_.Integer(0,1);out_.Integer(records_,8);info_.checksum=out_.Hash();
      out_.Integer(info_.checksum,8,false);out_.Flush();
      info_.records=records_;info_.bytes=out_.Bytes();finished_=true;
    }
    return info_;
  }
 private:
  checkpoint_detail::Output out_;
  GridSpec grid_;
  std::uint64_t records_;
  bool finished_;
  FileInfo info_;
};

class PartReader {
 public:
  PartReader(std::istream& stream,const GridSpec& grid,const FileInfo& expected):
      in_(stream),grid_(grid),expected_(expected),records_(0),finished_(false) {
    ValidateGrid(grid_);
    char magic[8];in_.Raw(magic,8);
    if(std::memcmp(magic,"EX46PART",8)!=0 || in_.Integer(4)!=1u)
      throw std::runtime_error("Unsupported checkpoint part format/version");
    if(!SameGrid(checkpoint_detail::ReadGrid(in_),grid_))
      throw std::runtime_error("Checkpoint part grid differs from its manifest");
    if(expected_.bytes<checkpoint_detail::CheckedAdd(in_.Bytes(),17u))
      throw std::runtime_error("Checkpoint part byte count is too small");
    if(expected_.records>(expected_.bytes-in_.Bytes()-17u)/33u)
      throw std::runtime_error("Checkpoint part record count cannot fit its declared size");
  }
  bool Next(CellRecord& record) {
    if(finished_) return false;
    const std::uint64_t tag=in_.Integer(1);
    if(tag==0) {
      const std::uint64_t stated=in_.Integer(8), hash=in_.Hash(), stored=in_.Integer(8,false);
      if(stated!=records_ || records_!=expected_.records || stored!=hash || hash!=expected_.checksum || in_.Bytes()!=expected_.bytes)
        throw std::runtime_error("Checkpoint part count, length or checksum mismatch");
      in_.RequireEnd();finished_=true;return false;
    }
    if(tag!=1 || records_>=expected_.records)
      throw std::runtime_error("Invalid or excess checkpoint cell record");
    record.meshLevel=static_cast<unsigned>(in_.Integer(4));record.key.nativeLevel=static_cast<unsigned>(in_.Integer(4));
    for(std::uint64_t& index:record.key.index) index=in_.Integer(8);
    ValidateKey(grid_,record.key);
    if(record.key.nativeLevel>record.meshLevel)
      throw std::runtime_error("Checkpoint cell native level exceeds mesh level");
    record.values.resize(ValuesPerCell(grid_,record.meshLevel));
    for(double& value:record.values) {
      value=DoubleFromBits(in_.Integer(8));
      if(!std::isfinite(value)) throw std::runtime_error("Nonfinite checkpoint field coefficient");
    }
    records_=checkpoint_detail::CheckedAdd(records_,1u);
    if(in_.Bytes()>expected_.bytes) throw std::runtime_error("Checkpoint part exceeds its declared size");
    return true;
  }
  void Finish() {CellRecord discard;while(Next(discard)) {}}
 private:
  checkpoint_detail::Input in_;
  GridSpec grid_;
  FileInfo expected_;
  std::uint64_t records_;
  bool finished_;
};

inline void ValidateMetadata(const Metadata& metadata) {
  ValidateGrid(metadata.grid);
  if(metadata.parts.empty()) throw std::runtime_error("Checkpoint manifest has no parts");
  for(const auto& item:metadata.attributes)
    if(item.first.empty()) throw std::runtime_error("Checkpoint manifest contains an empty attribute name");
  std::set<std::string> names;
  for(const FileInfo& part:metadata.parts) {
    if(!checkpoint_detail::SafeFilename(part.name) || !names.insert(part.name).second || part.bytes<105u ||
       part.records>(part.bytes-105u)/33u)
      throw std::runtime_error("Invalid or duplicate checkpoint part name/length");
  }
}

inline void WriteMetadata(std::ostream& stream,const Metadata& metadata) {
  ValidateMetadata(metadata);
  std::ostringstream body;body.imbue(std::locale::classic());
  body<<"EX46_CHECKPOINT 1\nGRID "<<metadata.grid.dimension<<' '<<metadata.grid.levelC<<' '
      <<metadata.grid.levelF<<' '<<metadata.grid.uniformLevels;
  for(unsigned x:metadata.grid.baseCells) body<<' '<<x;
  for(unsigned d=0;d<3;++d) body<<' '<<EncodeDouble(metadata.grid.minimum[d])<<' '<<EncodeDouble(metadata.grid.maximum[d]);
  body<<'\n';
  for(const auto& item:metadata.attributes)
    body<<"ATTR "<<checkpoint_detail::EncodeText(item.first)<<' '<<checkpoint_detail::EncodeText(item.second)<<'\n';
  for(const FileInfo& part:metadata.parts)
    body<<"PART "<<checkpoint_detail::EncodeText(part.name)<<' '<<part.records<<' '<<part.bytes<<' '<<Hex64(part.checksum)<<'\n';
  const std::string text=body.str();Checksum hash;hash.Add(text.data(),text.size());
  stream<<text<<"END "<<FormatUnsigned(metadata.attributes.size())<<' '<<FormatUnsigned(metadata.parts.size())<<' '<<Hex64(hash.Value())<<'\n';
  stream.flush();
  if(!stream) throw std::runtime_error("Cannot write checkpoint manifest");
}

inline Metadata ReadMetadata(std::istream& stream) {
  using namespace checkpoint_detail;
  Metadata metadata;Checksum hash;
  std::string line=ReadLine(stream);
  if(line!="EX46_CHECKPOINT 1") throw std::runtime_error("Unsupported checkpoint manifest format/version");
  HashLine(hash,line);line=ReadLine(stream);HashLine(hash,line);
  std::vector<std::string> tokens=Tokens(line);
  if(tokens.size()!=14u || tokens[0]!="GRID") throw std::runtime_error("Invalid checkpoint manifest grid");
  metadata.grid.dimension=ParseNativeUnsigned(tokens[1]);metadata.grid.levelC=ParseNativeUnsigned(tokens[2]);
  metadata.grid.levelF=ParseNativeUnsigned(tokens[3]);metadata.grid.uniformLevels=ParseNativeUnsigned(tokens[4]);
  for(unsigned d=0;d<3;++d) metadata.grid.baseCells[d]=ParseNativeUnsigned(tokens[5+d]);
  for(unsigned d=0;d<3;++d) {
    metadata.grid.minimum[d]=DecodeDouble(tokens[8+2*d]);metadata.grid.maximum[d]=DecodeDouble(tokens[9+2*d]);
  }
  ValidateGrid(metadata.grid);
  bool haveParts=false;
  for(;;) {
    line=ReadLine(stream);tokens=Tokens(line);
    if(tokens.empty()) throw std::runtime_error("Empty checkpoint manifest entry");
    if(tokens[0]=="END") {
      if(tokens.size()!=4u || ParseUnsigned(tokens[1])!=metadata.attributes.size() ||
         ParseUnsigned(tokens[2])!=metadata.parts.size() || ParseHex64(tokens[3])!=hash.Value())
        throw std::runtime_error("Checkpoint manifest count or checksum mismatch");
      if(stream.peek()!=std::char_traits<char>::eof() || stream.bad())
        throw std::runtime_error("Unexpected trailing checkpoint manifest data");
      ValidateMetadata(metadata);return metadata;
    }
    HashLine(hash,line);
    if(tokens[0]=="ATTR") {
      if(tokens.size()!=3u || haveParts) throw std::runtime_error("Invalid checkpoint attribute entry order");
      const std::string key=DecodeText(tokens[1]),value=DecodeText(tokens[2]);
      if(key.empty() || !metadata.attributes.insert(std::make_pair(key,value)).second)
        throw std::runtime_error("Empty or duplicate checkpoint attribute");
    } else if(tokens[0]=="PART") {
      if(tokens.size()!=5u) throw std::runtime_error("Invalid checkpoint part entry");
      haveParts=true;FileInfo part;part.name=DecodeText(tokens[1]);part.records=ParseUnsigned(tokens[2]);
      part.bytes=ParseUnsigned(tokens[3]);part.checksum=ParseHex64(tokens[4]);metadata.parts.push_back(part);
    } else throw std::runtime_error("Unknown checkpoint manifest entry");
  }
}

} // namespace ex46_restart
