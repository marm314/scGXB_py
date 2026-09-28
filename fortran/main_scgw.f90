program main_scgw

! Standard (non-Bogoliubov) T=0-contour scGW, for the same U=-9 Hubbard
! dimer FCIDUMP and grids as main.f90's scGWB run -- built on the
! broken-symmetry CDW RHF reference (the true ground state, E=-9.2222222222),
! matching what scgw_hubbard_cdw.py does in Python. The CDW guess is
! injected via QuAcK's own guess_type=5 (reads P_ao_form).

  implicit none
  include 'parameters.h'

  logical :: dotest, doaordm, writeMOs
  integer :: nBas, nOrb, nO, nNuc
  integer :: maxSCF, max_diis, guess_type
  integer :: maxSCF_GW, max_diis_GW, nfreqs
  double precision :: thresh, mix, level_shift
  double precision :: thresh_GW
  double precision :: ENuc, ERHF
  logical :: dolinGW, dophRPA, restart_scGW, verbose_scGW, chem_pot_scG, no_fock

  double precision, allocatable :: ZNuc(:), rNuc(:,:)
  double precision, allocatable :: S(:,:), T(:,:), V(:,:), Hc(:,:), X(:,:)
  double precision, allocatable :: dipole_int_AO(:,:,:)
  double precision, allocatable :: ERI_AO(:,:,:,:)
  double precision, allocatable :: vMAT(:,:)
  double precision, allocatable :: eHF(:), MOCoef(:,:), P(:,:), F(:,:)
  double precision, allocatable :: wcoord(:), wweight(:)

  character(len=256) :: working_dir
  integer :: iorb, jorb, korb, lorb, iunit
  double precision :: Znuc_dummy

  nBas = 2; nOrb = 2; nO = 1; nNuc = 2
  working_dir = './'

  allocate(ZNuc(nNuc), rNuc(nNuc,ncart)); ZNuc = 1d0; rNuc = 0d0; rNuc(2,3) = 0.7d0
  allocate(S(nBas,nBas), T(nBas,nBas), V(nBas,nBas), Hc(nBas,nBas), X(nBas,nOrb))
  allocate(dipole_int_AO(nBas,nBas,ncart))
  allocate(ERI_AO(nBas,nBas,nBas,nBas))

  call read_fcidump_1body(nBas,nOrb,ncart,S,T,V,Hc,X,dipole_int_AO,ENuc,Znuc_dummy)
  call read_fcidump_2body(nBas,ERI_AO)

  ! ---- inject the broken-symmetry CDW guess via P_ao_form (guess_type=5) ---
  iunit = 501
  open(unit=iunit, file='P_ao_form', form='formatted', status='replace')
  write(iunit,*) 2.0d0
  write(iunit,*) 0.0d0
  write(iunit,*) 0.0d0
  write(iunit,*) 0.0d0
  close(iunit)

  dotest=.false.; doaordm=.false.; writeMOs=.false.
  maxSCF=2000; thresh=1d-10; max_diis=5; guess_type=5; mix=0d0; level_shift=0d0

  allocate(eHF(nOrb), MOCoef(nBas,nOrb), P(nBas,nBas), F(nBas,nBas))

  call RHF(dotest,doaordm,maxSCF,thresh,max_diis,guess_type,mix,level_shift,writeMOs, &
           nNuc,ZNuc,rNuc,ENuc,nBas,nOrb,nO,S,T,V,Hc,ERI_AO,dipole_int_AO,X,          &
           ERHF,eHF,MOCoef,P,F,working_dir)

  write(*,'(a,f16.10)') ' RHF (CDW guess) total energy : ', ERHF

! ----------------------------- scGW step -------------------------------------
  maxSCF_GW      = 256
  thresh_GW      = 1d-6
  max_diis_GW    = 5
  dolinGW        = .true.
  dophRPA        = .true.
  restart_scGW   = .false.
  verbose_scGW   = .false.
  chem_pot_scG   = .false.
  no_fock        = .false.
  nfreqs         = 30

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
  wcoord = 0d0; wweight = 0d0

  call scGW_AO_itau_iw(nBas,nOrb,nO,maxSCF_GW,thresh_GW,max_diis_GW,dolinGW,dophRPA,restart_scGW, &
                       verbose_scGW,chem_pot_scG,no_fock,ENuc,Hc,S,X,P,MOCoef,eHF,nfreqs,        &
                       wcoord,wweight,vMAT,ERI_AO)

end program main_scgw
