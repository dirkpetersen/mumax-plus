#pragma once

#include <memory>
#include <string>

#include "dist.hpp"
#include "fieldquantity.hpp"
#include "grid.hpp"

class CuField;
class System;

class Variable : public FieldQuantity {
 public:
  Variable(std::shared_ptr<const System> system,
           int ncomp,
           std::string name = "",
           std::string unit = "");
  ~Variable();

  int ncomp() const;
  std::shared_ptr<const System> system() const;
  std::string name() const;
  std::string unit() const;

  Field eval() const;

  /** The field, with its halo rows (if split) up to date. */
  const Field& field() const;
  /** The field without a wait for a halo exchange in transit: only the owned
   *  rows are valid. For work that runs while the halo rows are sent. */
  const Field& fieldOwnedRows() const;

  virtual void set(const Field&) const;
  virtual void set(real) const;
  virtual void set(real3) const;
  virtual void setInRegion(const unsigned int, real) const;
  virtual void setInRegion(const unsigned int, real3) const;

  // Assignment operators which call the respective set function
  void operator=(const Field& f) const { set(f); }
  void operator=(real val) const { set(val); }
  void operator=(real3 val) const { set(val); }

 protected:
  Field* field_;
  // set() starts the halo exchange; field(), eval() and the setters finish it
  mutable HaloExchange halo_;

 private:
  std::string name_;
  std::string unit_;
};

// Exactly the same as variable, but when values are set, the values are
// normalized
class NormalizedVariable : public Variable {
 public:
  NormalizedVariable(std::shared_ptr<const System> system,
                     int ncomp,
                     std::string name = "",
                     std::string unit = "");
  void set(const Field&) const;
  void set(real) const;
  void set(real3) const;
  void setInRegion(const unsigned int, real) const;
  void setInRegion(const unsigned int, real3) const;
};
