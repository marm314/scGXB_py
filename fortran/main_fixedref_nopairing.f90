program main_fixedref

! Same as main.f90 but SKIPS RHF/RHFB entirely: the mean-field reference
! (F, Delta, mu) is hardcoded to the exact converged values fortran_iw's
! finite-temperature run reached (the T=0 degenerate BCS-type solution,
! E=-9.2222222222, mu=-4.5), so the T=0-contour scGWB_AO_itau_iw loop can
! be compared against the finite-T IR-basis loop starting from an
! IDENTICAL reference -- isolating any RHFB path-dependence from a
! genuine difference in the two GW-loop formulations.

  implicit none
  include 'parameters.h'

  integer :: nBas, nOrb, nOrb_twice, nfreqs
  integer :: maxSCF_GW, max_diis_GW
  double precision :: thresh_GW
  double precision :: ENuc, core_energy, Znuc_dummy
  double precision :: sigma, sign_XoB, chem_pot
  logical :: dolinGW, dophRPA, restart_scGWB, verbose_scGWB, chem_pot_scG, no_h_hfb

  double precision, allocatable :: S(:,:), T(:,:), V(:,:), Hc(:,:), X(:,:)
  double precision, allocatable :: dipole_int_AO(:,:,:)
  double precision, allocatable :: ERI_AO(:,:,:,:)
  double precision, allocatable :: vMAT(:,:)
  double precision, allocatable :: P(:,:), F(:,:), Panom(:,:), Delta(:,:), MOCoef(:,:)
  double precision, allocatable :: eQP_state(:), U_QP(:,:)
  double precision, allocatable :: wcoord(:), wweight(:)

  double precision :: H_HFB(4,4), Wvec(4,4), wq(4), Work(80)
  integer :: iorb, jorb, korb, lorb, ii, jj, info

  nBas = 2; nOrb = 2; nOrb_twice = 4

  allocate(S(nBas,nBas), T(nBas,nBas), V(nBas,nBas), Hc(nBas,nBas), X(nBas,nOrb))
  allocate(dipole_int_AO(nBas,nBas,ncart))
  allocate(ERI_AO(nBas,nBas,nBas,nBas))

  call read_fcidump_1body(nBas,nOrb,ncart,S,T,V,Hc,X,dipole_int_AO,ENuc,Znuc_dummy)
  call read_fcidump_2body(nBas,ERI_AO)
  core_energy = ENuc

  allocate(P(nBas,nBas), F(nBas,nBas), Panom(nBas,nBas), Delta(nBas,nBas), MOCoef(nBas,nOrb))
  allocate(eQP_state(nOrb_twice), U_QP(nOrb_twice,nOrb_twice))

  ! -------- hardcoded reference: SAME F (depends only on normal P=diag(1,1)),
  ! -------- but Delta/Panom forced to ZERO (no pairing at all) -------------
  F = 0d0
  F(1,1) = -4.5d0; F(2,2) = -4.5d0
  F(1,2) = -1.0d0; F(2,1) = -1.0d0
  Delta = 0d0
  chem_pot = -4.5d0
  MOCoef = 0d0
  MOCoef(1,1) = 1d0; MOCoef(2,2) = 1d0

  H_HFB = 0d0
  do ii=1,nBas
   do jj=1,nBas
    H_HFB(ii,jj)           = F(ii,jj) - merge(chem_pot,0d0,ii==jj)
    H_HFB(nBas+ii,nBas+jj) = -(F(ii,jj) - merge(chem_pot,0d0,ii==jj))
    H_HFB(ii,nBas+jj)      = Delta(ii,jj)
    H_HFB(nBas+ii,jj)      = Delta(ii,jj)
   enddo
  enddo
  Wvec = H_HFB
  call dsyev('V','U', nOrb_twice, Wvec, nOrb_twice, wq, Work, 80, info)
  eQP_state = wq
  U_QP = Wvec

  write(*,*) 'DEBUG eQP_state =', eQP_state

  ! T=0 sharp occupation: fill the lowest nOrb (negative-energy) quasiparticles
  P = 0d0; Panom = 0d0
  do ii=1,nOrb_twice/2
   do iorb=1,nBas
    do jorb=1,nBas
     P(iorb,jorb)     = P(iorb,jorb)     + 2d0*U_QP(iorb,ii)*U_QP(jorb,ii)
     Panom(iorb,jorb) = Panom(iorb,jorb) + U_QP(iorb,ii)*U_QP(nBas+jorb,ii)
    enddo
   enddo
  enddo

  write(*,*) 'DEBUG P ='
  write(*,'(2f14.8)') P
  write(*,*) 'DEBUG Panom ='
  write(*,'(2f14.8)') Panom
  write(*,*) 'DEBUG Tr[P] =', P(1,1)+P(2,2)

! ----------------------------- scGWB step -----------------------------------
  maxSCF_GW      = 256
  thresh_GW      = 1d-6
  max_diis_GW    = 5
  dolinGW        = .true.
  dophRPA        = .true.
  restart_scGWB  = .false.
  verbose_scGWB  = .false.
  chem_pot_scG   = .false.
  no_h_hfb       = .false.
  sign_XoB       = 1.0d0
  nfreqs         = 30
  sigma          = 1.0d0

  allocate(vMAT(nBas*nBas,nBas*nBas))
  do iorb=1,nBas
   do jorb=1,nBas
    do korb=1,nBas
     do lorb=1,nBas
      vMAT(1+(korb-1)+(iorb-1)*nOrb,1+(lorb-1)+(jorb-1)*nOrb)=ERI_AO(iorb,jorb,korb,lorb)
     enddo
    enddo
   enddo
  enddo

  allocate(wcoord(nfreqs), wweight(nfreqs))
  wcoord = 0d0
  wweight = 0d0

  call scGWB_AO_itau_iw(nBas,nOrb,nOrb_twice,maxSCF_GW,thresh_GW,max_diis_GW,dolinGW,dophRPA, &
                        restart_scGWB,verbose_scGWB,chem_pot_scG,no_h_hfb,ENuc,Hc,S,X,P,Panom, &
                        MOCoef,eQP_state,chem_pot,sigma,sign_XoB,nfreqs,                       &
                        wcoord,wweight,U_QP,vMAT,ERI_AO)

end program main_fixedref
