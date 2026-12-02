#pragma once

#include "TwoPhaseQuadrature.hpp"
#include "TwoPhaseCutDetection.hpp"

void RestrictPWDCField(MultiLevelSolution &mlSol, const std::string &CName, const unsigned level0, const unsigned level1) {
  MultiLevelMesh &mlMsh = *mlSol.GetMultilevelMesh();

  const unsigned solIndex = mlSol.GetIndex(CName.c_str());
  const unsigned solType = mlSol.GetSolutionType(CName.c_str());

  if(solType != 3) {
    std::cout << "Error! The C Field is not PWC\n" << std::endl;
    abort();
  }

  for(int l = level1; l > level0; l--) {
    Mesh &msh_l = *mlMsh.GetLevel(l);
    Mesh &msh_lm1 = *mlMsh.GetLevel(l - 1);

    const unsigned iproc = msh_l.processor_id();
    const unsigned dim = msh_l.GetDimension();
    const unsigned maxNumberOfChildren = 1u << dim;

    auto &solC_l = (mlSol.GetSolutionLevel(l))->_Sol[solIndex];
    auto &solC_lm1 = (mlSol.GetSolutionLevel(l - 1))->_Sol[solIndex];

    NumericVector *father = NumericVector::build().release();
    father->init(*solC_l);
    father->zero();

    for(unsigned iel_lm1 = msh_lm1._elementOffset[iproc];
    iel_lm1 < msh_lm1._elementOffset[iproc + 1];
    iel_lm1++) {
      const unsigned numberOfChildren = msh_lm1.GetRefinedElementIndex(iel_lm1) ? maxNumberOfChildren : 1;

      for(unsigned j = 0; j < numberOfChildren; j++) {
        const unsigned iel_l = msh_lm1.el->GetChildElement(iel_lm1, j);

        father->set(iel_l, iel_lm1);
      }
    }

    father->close();

    solC_lm1->zero();

    auto el_lm1 = msh_lm1.el;
    auto el_l = msh_l.el;

    for(unsigned iel_l = msh_l._elementOffset[iproc];
    iel_l < msh_l._elementOffset[iproc + 1];
    iel_l++) {
      const unsigned iel_lm1 = static_cast<unsigned>((*father)(iel_l));

      double value_l = (*solC_l)(iel_l);

      solC_lm1->add(iel_lm1, value_l);

      // if (value_l == 0.) {
      //   el_l->SetElementMaterial(iel_l, 4);
      // }
      // else if (value_l < 0.9) {
      //   el_l->SetElementMaterial(iel_l, 3);
      // }
    }

    solC_lm1->close();

    const double tol = 1.e-10;

    for(unsigned iel_lm1 = msh_lm1._elementOffset[iproc];
    iel_lm1 < msh_lm1._elementOffset[iproc + 1];
    iel_lm1++) {
      if(msh_lm1.GetRefinedElementIndex(iel_lm1)) {
        const double value = (*solC_lm1)(iel_lm1);

        if(value <= tol) {
          solC_lm1->set(iel_lm1, 0.);
          // el_lm1->SetElementMaterial(iel_lm1, 4);
        }
        else if(value >= maxNumberOfChildren - tol) {
          solC_lm1->set(iel_lm1, 1.);
        }
        else {
          solC_lm1->set(iel_lm1, 0.5);
          // el_lm1->SetElementMaterial(iel_lm1, 3);
        }
      }
    }

    solC_lm1->close();

    delete father;
  }
}

template <class PsiType>
void InitLevelSet(MultiLevelSolution & mlSol, const std::string & name, const PsiType & psi2D) {
  MultiLevelMesh &mlMsh = *mlSol.GetMultilevelMesh();
  const unsigned level = mlMsh.GetNumberOfLevels() - 1u;
  Mesh &msh = *mlMsh.GetLevel(level);
  Solution &sol = *mlSol.GetLevel(level);
  const unsigned iproc = msh.processor_id();
  const unsigned dim = msh.GetDimension();

  unsigned solIndex = mlSol.GetIndex(name.c_str());
  unsigned solType = mlSol.GetSolutionType(name.c_str());

  const unsigned xType = 2u; // coordinate field type

  auto &xv = msh._topology->_Sol;
  std::vector<double> x(dim);

  const unsigned offset = msh._elementOffset[iproc];
  const unsigned offsetp1 = msh._elementOffset[iproc + 1];

  auto &solVec = sol._Sol[solIndex];

  solVec->zero();

  // Loop over local elements and interpolate psi2D at solution DoFs
  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    const unsigned nDof = msh.GetElementDofNumber(iel, solType);

    for (unsigned i = 0; i < nDof; ++i) {
      // Get physical coordinates of the current DoF
      const unsigned xDof = msh.GetSolutionDof(i, iel, xType);
      for (unsigned k = 0; k < dim; ++k) {
        x[k] = (*xv[k])(xDof);
      }

      // Evaluate and assign field value
      const unsigned solDof = msh.GetSolutionDof(i, iel, solType);
      solVec->set(solDof, psi2D(x));
    }
  }

  solVec->close();
}

void UpdateColorFunction(MultiLevelSolution & mlSol, const std::string & psiName, const std::string & cName) {
  MultiLevelMesh &mlMsh = *mlSol.GetMultilevelMesh();
  const unsigned level = mlMsh.GetNumberOfLevels() - 1u;
  Mesh &msh = *mlMsh.GetLevel(level);
  Solution &sol = *mlSol.GetLevel(level);
  const unsigned iproc = msh.processor_id();
  const unsigned dim = msh.GetDimension();

  unsigned psiIndex = mlSol.GetIndex(psiName.c_str());
  unsigned psiType = mlSol.GetSolutionType(psiName.c_str());

  unsigned cIndex = mlSol.GetIndex(cName.c_str());

  const unsigned offset = msh._elementOffset[iproc];
  const unsigned offsetp1 = msh._elementOffset[iproc + 1];

  auto &psiVec = sol._Sol[psiIndex];
  auto &cVec = sol._Sol[cIndex];

  cVec->zero();

  // Loop over local elements and interpolate psi2D at solution DoFs
  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    const unsigned nDof = msh.GetElementDofNumber(iel, psiType);
    std::vector<double> nodalValues(nDof);
    for(unsigned i = 0; i < nDof; ++i) nodalValues[i] = (*psiVec)(msh.GetSolutionDof(i,iel,psiType));
    const int phase = ClassifyTwoPhaseCell(static_cast<GeomElType>(msh.GetElementType(iel)),nodalValues);
    cVec->set(iel,phase == 0 ? 0.5 : (phase > 0 ? 1. : 0.));
  }
  cVec->close();
}
