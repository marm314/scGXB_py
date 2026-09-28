program main

! Minimal standalone driver: read a Hubbard dimer FCIDUMP, run RHF, then
! RHFB, then scGWB_AO_itau_iw, mirroring the settings used in the
! reference run 9.0.out for U=-9: temperature=5.0, sigma=1.0,
! sign_XoB=+1, chem_pot_scG=F, nfreqs=30, dolinGW=T, dophRPA=T.

  implicit none
  include 'parameters.h'

  logical :: dotest, doaordm, writeMOs
  integer :: nBas, nOrb, nOrb_twice, nO, nNuc
  integer :: maxSCF, max_diis, guess_type
  integer :: maxSCF_GW, max_diis_GW, nfreqs
  double precision :: thresh, mix, level_shift
  double precision :: thresh_GW
  double precision :: ENuc, ERHF, EHFB
  double precision :: temperature, sigma, sign_XoB, chem_pot
  logical :: error_P, chem_pot_hf, restart_hfb
  logical :: dolinGW, dophRPA, restart_scGWB, verbose_scGWB, chem_pot_scG, no_h_hfb

  double precision, allocatable :: ZNuc(:), rNuc(:,:)
  double precision, allocatable :: S(:,:), T(:,:), V(:,:), Hc(:,:), X(:,:)
  double precision, allocatable :: dipole_int_AO(:,:,:)
  double precision, allocatable :: ERI_AO(:,:,:,:)
  double precision, allocatable :: vMAT(:,:)
  double precision, allocatable :: eHF(:), MOCoef(:,:), P(:,:), F(:,:)
  double precision, allocatable :: Panom(:,:), Delta(:,:)
  double precision, allocatable :: eQP_state(:), U_QP(:,:)
  double precision, allocatable :: wcoord(:), wweight(:)

  character(len=256) :: working_dir
  integer :: iorb, jorb, korb, lorb
  double precision :: Znuc_dummy

! ------------------------- lattice sizes (dimer) --------------------------
  nBas = 2
  nOrb = 2
  nOrb_twice = nOrb + nOrb
  nO   = 1                 ! 1 electron pair (nelec=2, half filling)
  nNuc = 2                 ! dummy H2 placeholder -- overridden by FCIDUMP
  working_dir = './'

  allocate(ZNuc(nNuc), rNuc(nNuc,ncart))
  ZNuc = 1d0
  rNuc = 0d0
  rNuc(2,3) = 0.7d0

  allocate(S(nBas,nBas), T(nBas,nBas), V(nBas,nBas), Hc(nBas,nBas), X(nBas,nOrb))
  allocate(dipole_int_AO(nBas,nBas,ncart))
  allocate(ERI_AO(nBas,nBas,nBas,nBas))

! --------------------------- read the FCIDUMP ------------------------------
  call read_fcidump_1body(nBas,nOrb,ncart,S,T,V,Hc,X,dipole_int_AO,ENuc,Znuc_dummy)
  call read_fcidump_2body(nBas,ERI_AO)

  write(*,*)
  write(*,*) 'Hc from FCIDUMP:'
  do iorb=1,nBas
   write(*,'(*(f12.6))') Hc(iorb,:)
  enddo
  write(*,*) 'Nonzero ERI_AO(i,j,k,l):'
  do iorb=1,nBas
   do jorb=1,nBas
    do korb=1,nBas
     do lorb=1,nBas
      if(abs(ERI_AO(iorb,jorb,korb,lorb))>1d-12) &
       write(*,'(4i3,f12.6)') iorb,jorb,korb,lorb,ERI_AO(iorb,jorb,korb,lorb)
     enddo
    enddo
   enddo
  enddo

! ------------------------------- RHF step ----------------------------------
  dotest    = .false.
  doaordm   = .false.
  maxSCF    = 2000
  thresh    = 1d-8
  max_diis  = 5
  guess_type = 5
  mix       = 0d0
  level_shift = 0d0
  writeMOs  = .false.

  allocate(eHF(nOrb), MOCoef(nBas,nOrb), P(nBas,nBas), F(nBas,nBas))

  call RHF(dotest,doaordm,maxSCF,thresh,max_diis,guess_type,mix,level_shift,writeMOs, &
           nNuc,ZNuc,rNuc,ENuc,nBas,nOrb,nO,S,T,V,Hc,ERI_AO,dipole_int_AO,X,          &
           ERHF,eHF,MOCoef,P,F,working_dir)

! ------------------------------- RHFB step ----------------------------------
  error_P     = .false.
  chem_pot_hf = .false.
  restart_hfb = .false.
  temperature = 5.0d0
  sigma       = 1.0d0

  allocate(Panom(nBas,nBas), Delta(nBas,nBas))
  allocate(eQP_state(nOrb_twice), U_QP(nOrb_twice,nOrb_twice))

  call RHFB(dotest,doaordm,maxSCF,thresh,max_diis,error_P,nNuc,ZNuc,rNuc,ENuc,      &
            nBas,nOrb,nOrb_twice,nO,S,T,V,Hc,ERI_AO,dipole_int_AO,X,EHFB,eHF,MOCoef, &
            P,Panom,F,Delta,temperature,sigma,chem_pot_hf,chem_pot,restart_hfb,     &
            U_QP,eQP_state)

! ----------------------------- scGWB step -----------------------------------
  maxSCF_GW      = 256
  thresh_GW      = 1d-6
  max_diis_GW    = 5
  dolinGW        = .true.     ! do_linDM_GW = T in the reference options
  dophRPA        = .true.
  restart_scGWB  = .false.
  verbose_scGWB  = .false.
  chem_pot_scG   = .false.    ! adj_chem_pot_scGW = F in the reference options
  no_h_hfb       = .false.
  sign_XoB       = 1.0d0      ! change_sign_XoB = T in the reference options
  nfreqs         = 30         ! matches the grids txt files (Npoints = 30)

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

end program main
