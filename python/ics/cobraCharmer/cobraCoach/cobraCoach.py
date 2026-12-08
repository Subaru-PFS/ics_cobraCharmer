from importlib import reload
import logging
import numpy as np
import pathlib
import time

from ics.cobraCharmer.cobraCoach import calculus
from ics.cobraCharmer.cobraCoach.speedModel import SpeedModel

from ics.cobraCharmer.cobraCoach.mcs import camera
from ics.cobraCharmer import pfi as pfiControl
from ics.cobraCharmer import targetValidation
import ics.cobraCharmer.pfiDesign as pfiDesign
from ics.cobraCharmer import func
from ics.cobraCharmer.utils import butler as cbutler
from pfs.utils import butler 
import pfs.utils.coordinates.transform as transformUtils

from pfs.utils.database import opdb

DEFAULT_EXPTIME = 0.8
"""Seconds.  The exposure time an MCS frame is taken at until a caller sets another:
the camera substitutes the same value for a missing one, so leaving expTime unset used
to reach it as None and be filled in out of sight."""


class CobraCoach():
    nCobrasPerModule = 57
    nModules = 42
    thetaHomeSteps = 10000
    phiHomeSteps = 5000

    constantSpeedMode = False
    mmTheta = None
    mmPhi = None
    mmThetaSlow = None
    mmPhiSlow = None
    maxSegments = 10
    maxStepsPerSeg = 100
    maxTotalSteps = 2000

    """
    There are three modes for cobra operation:
    normalMode 
        The default mode, cobras can move both theta and phi arms.
    thetaMode:
        In this mode, only theta arms can be moved. Use this mode to generate theta motormaps
        and 1-Dim theta convergence test.
    phiMode:
        In this mode, only phi arms can be moved. Use this mode to generate phi motormaps
        and do 1-Dim phi convergence test.
    """
    normalMode = 0
    thetaMode = 1
    phiMode = 2

    thetaDtype = np.dtype(dict(names=['center', 'ccwHome', 'cwHome', 'angle'],
                               formats=['c8', 'f4', 'f4', 'f4']))
    phiDtype = np.dtype(dict(names=['center', 'ccwHome', 'cwHome', 'angle'],
                             formats=['c8', 'f4', 'f4', 'f4']))
    cobraDtype = np.dtype(dict(names=['position', 'thetaAngle', 'phiAngle', 'detected'],
                               formats=['c8', 'f4', 'f4', '?']))
    # A synchronized move: both motors of a cobra run the same number of steps, started
    # together, the one with fewer steps slowed down by lowering its on-time.  See
    # CobraCoach._syncArms.
    syncDtype = np.dtype(dict(names=['mask', 'thetaOntimeFactor', 'phiOntimeFactor',
                                     'thetaSpeedRatio', 'phiSpeedRatio'],
                              formats=['?', 'f4', 'f4', 'f4', 'f4']))
    moveDtype = np.dtype(dict(names=['thetaSteps', 'movedTheta', 'expectedTheta', 'thetaOntime', 'thetaFast',
                                     'phiSteps', 'movedPhi', 'expectedPhi', 'phiOntime', 'phiFast'],
                              formats=['i4', 'f4', 'f4', 'f4', '?', 'i4', 'f4', 'f4', 'f4', '?']))

    def __init__(self, fpgaHost='localhost', loadModel=True, logLevel=logging.INFO,
                 trajectoryMode=False, rootDir=None, actor=None, cmd=None,
                 simDataPath=None):
        self.logger = logging.getLogger('cobraCoach')
        self.logger.setLevel(logLevel)

        self.runManager = cbutler.RunTree(doCreate=False, rootDir=rootDir)
        self.calibModel = None
        self.pfi = None
        self.cam = None
        self.fpgaHost = fpgaHost

        

        # scaling model
        self.useScaling = True
        self.thetaScaleFactor = 4.0
        self.phiScaleFactor = 4.0
        self.minThetaStepsForScaling = 10
        self.minPhiStepsForScaling = 10
        self.constantThetaSpeed = np.deg2rad(0.06)
        self.constantPhiSpeed = np.deg2rad(0.06)
        # On-time to speed models, shared with self.pfi on connect.
        self.thetaModel = SpeedModel.forMotor('theta')
        self.phiModel = SpeedModel.forMotor('phi')
        # How a measured move updates the on-time scale; see calculus.ontimeCorrection.
        # 'damped' corrects a fixed 1/scaleFactor of the error; 'adaptive' weighs the
        # correction by how well the move was measured.
        self.scalingMode = 'damped'
        self.positionNoise = 0.005    # mm, one MCS spot position, 'adaptive' only
        self.speedPrior = 0.3         # relative motor speed uncertainty, 'adaptive' only
        # A synchronized move never lowers an on-time below this; a cobra that would need
        # to is moved the usual way.  A guess at where the motors stop running reliably,
        # just under the ~0.020 the phi slow maps already use: calibrate on the bench.
        self.minSyncOntime = 0.018
        # How a synchronized move shares the speed change between the motors: 0 only
        # slows the motor with fewer steps, 0.5 speeds the other up as much as it slows
        # this one (see _syncArms).
        self.syncBalance = 0.5

        # create cobra trajectory
        self.trajectoryMode = trajectoryMode
        self.trajectory = None
        
        if loadModel:
            self.loadModel()
        
        self.simMode=False
        if simDataPath is not None:
            self.simMode = True
            self.simDataPath = simDataPath
        
        self.actor = actor
        self.cmd = cmd

        self.frameNum = None
        self.expTime = DEFAULT_EXPTIME

        butlerResource = butler.Butler()

        self.fiducialsModel = butlerResource.get('fiducials')
        self.blackdotModel = butlerResource.get('black_dots')


    def loadModel(self, file=None, version='ALL', moduleVersion=None, camSplit=28):
        if file is not None:
            self.calibModel = pfiDesign.PFIDesign(file)
        else:
            self.calibModel = pfiDesign.PFIDesign.loadPfi(version, moduleVersion)
        
        self.calibModel.fixModuleIds()

        self.camSplit = camSplit

        # define the cobras and index
        self._setupCobras()

        # cobra position and movement status
        self.mode = self.normalMode
        self.thetaInfo = np.zeros(self.nCobras, dtype=self.thetaDtype)
        self.phiInfo = np.zeros(self.nCobras, dtype=self.phiDtype)
        self.cobraInfo = np.zeros(self.nCobras, dtype=self.cobraDtype)
        self.moveInfo = np.zeros(self.nCobras, dtype=self.moveDtype)
        self.thetaInfoIsValid = False
        self.phiInfoIsValid = False

        self.connect()

    def setScaling(self, enabled=True, thetaScaleFactor=None, phiScaleFactor=None,
                   minThetaSteps=None, minPhiSteps=None, thetaScaling=None, phiScaling=None,
                   mode=None, positionNoise=None, speedPrior=None):
        """ enable/disable motor scaling

        mode : {'damped', 'adaptive'}, how a measured move updates the on-time scale.
        positionNoise, speedPrior : tuning for 'adaptive'; see calculus.ontimeCorrection.
        """
        self.useScaling = enabled
        if mode is not None:
            if mode not in ('damped', 'adaptive'):
                raise ValueError(f"mode must be 'damped' or 'adaptive', not {mode}")
            self.scalingMode = mode
        if positionNoise is not None:
            self.positionNoise = positionNoise
        if speedPrior is not None:
            self.speedPrior = speedPrior
        if thetaScaleFactor is not None:
            self.thetaScaleFactor = thetaScaleFactor
        if phiScaleFactor is not None:
            self.phiScaleFactor = phiScaleFactor
        if minThetaSteps is not None:
            self.minThetaStepsForScaling = minThetaSteps
        if minPhiSteps is not None:
            self.minPhiStepsForScaling = minPhiSteps
        if thetaScaling is not None:
            if len(thetaScaling) != self.nCobras:
                raise ValueError(f'len(thetaScaling) should equal to {self.nCobras}')
            self.thetaScaling = thetaScaling
        if phiScaling is not None:
            if len(phiScaling) != self.nCobras:
                raise ValueError(f'len(phiScaling) should equal to {self.nCobras}')
            self.phiScaling = phiScaling

    def _setupCobras(self):
        """ define the broken/good cobras """
        cobras = []
        for i in self.calibModel.findAllCobras():
            c = func.Cobra(self.calibModel.moduleIds[i],
                           self.calibModel.positionerIds[i])
            cobras.append(c)
        self.allCobras = np.array(cobras)
        self.nCobras = len(self.allCobras)

        brokens = [i+1 for i,c in enumerate(self.allCobras) if
                   self.calibModel.fiberIsBroken(c.cobraNum, c.module)]
        visibles = [e for e in range(1, self.nCobras+1) if e not in brokens]
        if len(brokens) > 0:
            self.logger.warning("setting invisible cobras: %s", brokens)

        self.invisibleIdx = np.array(brokens, dtype='i4') - 1
        self.visibleIdx = np.array(visibles, dtype='i4') - 1
        self.invisibleCobras = self.allCobras[self.invisibleIdx]
        self.visibleCobras = self.allCobras[self.visibleIdx]

        goodNums = [i+1 for i,c in enumerate(self.allCobras) if
                   self.calibModel.cobraIsGood(c.cobraNum, c.module)]
        badNums = [e for e in range(1, self.nCobras+1) if e not in goodNums]
        if len(badNums) > 0:
            self.logger.warning("setting bad cobras: %s", badNums)

        self.goodIdx = np.array(goodNums, dtype='i4') - 1
        self.badIdx = np.array(badNums, dtype='i4') - 1
        self.goodCobras = self.allCobras[self.goodIdx]
        self.badCobras = self.allCobras[self.badIdx]

        # partition cobras into odd and even sets
        self.oddCobras = []
        self.evenCobras = []
        for c in self.allCobras:
            if c.cobraNum % 2 == 0:
                self.evenCobras.append(c)
            else:
                self.oddCobras.append(c)
        self.oddCobras = np.array(self.oddCobras)
        self.evenCobras = np.array(self.evenCobras)

        # default is all enabled for scaling
        self.thetaScaling = np.full(self.nCobras, True)
        self.phiScaling = np.full(self.nCobras, True)



    def showStatus(self):
        """ show current cobra status """
        if self.mode == self.thetaMode:
            self.logger.info('Operate in THETA mode')

            if self.thetaInfoIsValid:
                localAngles = np.rad2deg(self.thetaInfo['angle'])
                self.logger.info(f'angles from CCW hard stops: {np.round(localAngles,1)}')
                globalAngles = np.rad2deg((self.thetaInfo['angle'] + self.calibModel.tht0) % (np.pi*2))
                self.logger.info(f'angles in global coordinate: {np.round(globalAngles,1)}')
            else:
                self.logger.info('Theta geometry is not set')

        elif self.mode == self.phiMode:
            self.logger.info('Operate in PHI mode')

            if self.phiInfoIsValid:
                localAngles = np.rad2deg(self.phiInfo['angle'])
                self.logger.info(f'angles from CCW hard stops: {np.round(localAngles,1)}')
                globalAngles = np.rad2deg(self.phiInfo['angle'] + self.calibModel.phiIn + np.pi)
                self.logger.info(f'angles from theta arms: {np.round(globalAngles,1)}')
            else:
                self.logger.info('Phi geometry is not set')

        else:
            self.logger.info('Operate in NORMAL mode')

            localAngles = np.rad2deg(self.cobraInfo['thetaAngle'])
            self.logger.info(f'Theta angles from CCW hard stops: {np.round(localAngles,1)}')
            globalAngles = np.rad2deg((self.cobraInfo['thetaAngle'] + self.calibModel.tht0) % (np.pi*2))
            self.logger.info(f'Theta angles in global coordinate: {np.round(globalAngles,1)}')

            localAngles = np.rad2deg(self.cobraInfo['phiAngle'])
            self.logger.info(f'Phi angles from CCW hard stops: {np.round(localAngles,1)}')
            globalAngles = np.rad2deg(self.cobraInfo['phiAngle'] + self.calibModel.phiIn + np.pi)
            self.logger.info(f'Phi angles in global coordinate: {np.round(globalAngles,1)}')

        self.logger.info(f'Current positions: {np.round(self.cobraInfo["position"],1)}')
        if self.useScaling:
            self.logger.info(f'Scaling enabled, mode: {self.scalingMode}, '
                             f'Scaling Factor: {self.thetaScaleFactor}/{self.phiScaleFactor}, '
                             f'Min Steps: {self.minThetaStepsForScaling}/{self.minPhiStepsForScaling}')
            if self.scalingMode == 'adaptive':
                self.logger.info(f'Position noise: {self.positionNoise} mm, speed prior: {self.speedPrior}')
        else:
            self.logger.info(f'Scaling disabled')

    def setMode(self, mode):
        if mode == 'normal':
            if self.mode != self.normalMode:
                self.mode = self.normalMode
            else:
                self.logger.info('Already in normal mode')
        elif mode == 'theta':
            if self.mode != self.thetaMode:
                self.mode = self.thetaMode
                self.thetaInfoIsValid = False
            else:
                self.logger.info('Already in theta mode')
        elif mode == 'phi':
            if self.mode != self.phiMode:
                self.mode = self.phiMode
                self.phiInfoIsValid = False
            else:
                self.logger.info('Already in phi mode')
        else:
            raise ValueError(f'parameter should be [normal, theta, phi]: {mode}')

    def getMode(self):
        if self.mode == self.phiMode:
            return 'phi'
        elif self.mode == self.thetaMode:
            return 'theta'
        else:
            return 'normal'

    def connect(self, setFreq=True):
        self.logger.info(f'cc connecting to {self.fpgaHost}....')
        self.runManager.newRun()

        # Initializing COBRA module
        reload(pfiControl)
        if self.trajectoryMode:
            self.pfi = pfiControl.PFI(doLoadModel=False,
                                      doConnect=False,
                                      logDir=self.runManager.logDir)
        else:
            self.pfi = pfiControl.PFI(fpgaHost=self.fpgaHost,
                                      doLoadModel=False,
                                      logDir=self.runManager.logDir)
        self.pfi.calibModel = self.calibModel
        self.pfi.thetaModel = self.thetaModel
        self.pfi.phiModel = self.phiModel

        if self.trajectoryMode:
            return

        if setFreq:
            if True:
                self.pfi.diag()
                self.pfi.power(0)
                time.sleep(1)
                self.pfi.reset()
                time.sleep(1)
                self.pfi.diag()
            else:
                self.pfi.power(0x3f)
                time.sleep(1)
                self.pfi.power(0x3f)
                time.sleep(1)
                self.pfi.reset()
                time.sleep(1)
                self.pfi.diag()
                time.sleep(1)
                self.pfi.power(0)
                time.sleep(1)
                self.pfi.power(0)
                time.sleep(1)
                self.pfi.reset()
                time.sleep(1)
                self.pfi.diag()
            
            self.pfi.calibModel = self.calibModel
            self.pfi.setFreq()        # initialize cameras
        try:
            #if self.actor is not None:
            #    self.cam = camera.cameraFactory(name='mcs',doClear=True, 
            #        runManager=self.runManager, actor=self.actor)
            #else:    
            if self.actor is not None:
                if self.simMode is False:
                    self.logger.info(f'MCS actor is given, try using mcsActor camera. simMode = {self.simMode}')
                    self.cam = camera.cameraFactory(name='mcsActor',doClear=True, runManager=self.runManager,
                                                    actor=self.actor, cmd=self.cmd)
                else:
                    self.logger.info(f'MCS actor is given, try using mcsActor camera in simulation mode')
                    self.cam = camera.cameraFactory(name='mcsActor',doClear=True,
                                                    runManager=self.runManager, actor=self.actor,
                                                    cmd=self.cmd, simulationPath=self.simDataPath)
            else:
                self.logger.info('MCS actor is not present, using RMOD camera')    
                self.cam = camera.cameraFactory(name='rmod',doClear=True, runManager=self.runManager)
        except Exception as e:
            self.logger.warning(f'Problem when connecting to camera: {e}')
            #self.cam = None


    def _getIndex(self, cobras):
        cIds = np.zeros(len(cobras), 'int')
        for c_i, c in enumerate(cobras):
            cIds[c_i] = self.calibModel.findCobraByModuleAndPositioner(c.module, c.cobraNum)

        return cIds

    def checkFiducialInterference(self, thetas, phis, unassignedCobraIndexies=None):
        """Cobra indices whose arm would interfere with a fiducial fiber.

        Deprecated shim.  The implementation is targetValidation.fiducialInterference,
        which works in (nCobras,) throughout; prefer calling it directly.  This
        signature forces callers to subset to goodIdx and then map the returned
        indices back, which is what it is kept only to avoid breaking.

        thetas/phis are local angles for self.goodIdx, as before.
        """
        fidAvoidance = targetValidation.loadFidAvoidance()

        # Angles are passed straight through: converting them to positions and back
        # could resolve to the other branch in the overlapping region and change the
        # verdict.  Unassigned cobras become NaN rather than dummy zeros plus a filter
        # list, so they drop out natively.
        allThetas = np.full(self.nCobras, np.nan)
        allPhis = np.full(self.nCobras, np.nan)
        allThetas[self.goodIdx] = thetas
        allPhis[self.goodIdx] = phis
        if unassignedCobraIndexies is not None:
            allThetas[np.asarray(unassignedCobraIndexies, dtype=int)] = np.nan

        hit = targetValidation.fiducialInterferenceFromAngles(
            self.calibModel, allThetas, allPhis, fidAvoidance)
        idx = np.flatnonzero(hit).tolist()
        self.logger.info(f"Total number of cobras with fiducial interference: {len(idx)}")
        return idx

    def exposeAndExtractPositions(self, name=None, guess=None, tolerance=None, 
                                  dbMatch = True, writeData = None, doStack=False):
        """ Take an exposure, measure centroids, match to cobras, save info.

        Args
        ----
        name : `str`
           Additional name for saved image file. File _always_ gets PFS-compliant name.
        guess : `ndarray` of complex coordinates
           Where to center searches. By default uses the cobra center.
        tolerance : `float`
           Additional factor to scale search region by. 1 = cobra radius (phi+theta)

        Returns
        -------
        positions : `ndarray` of complex
           The measured positions of our cobras.
           If no matching spot found, return the cobra center.

        Note
        ----
        Not at all convinced that we should return anything if no matching spot found.

        """

        cmd = self.actor.visitor.cmd
        frameNum = self.actor.visitor.getNextFrameNum()
        if not self.simMode:
            centroids, filename, bkgd = self.cam.expose(name,
                                                        exptime=self.expTime,
                                                        frameNum=frameNum,
                                                        cmd=cmd, doStack=doStack)

        self.frameNum = frameNum
        self.logger.info(f'Exposure done and frameNum = {self.frameNum}')

        # default: assume every cobra is detected; dbMatch path will override
        # any cobra whose spot_id == -1.
        self.cobraInfo['detected'] = True

        if dbMatch is True:
            '''
                We extract matching table from database instead of calling matching sequence.
            '''
            db = opdb.OpDB()
            match = db.query_dataframe('select * from cobra_match where '
                                       f'mcs_frame_id = {frameNum}').sort_values(by=['cobra_id']).reset_index()
            if match.empty:
                raise RuntimeError(f'no cobra_match rows for MCS frame {frameNum}: '
                                   'MCS did not identify the fibres, see its log')

            positions = match['pfi_center_x_mm'].values+match['pfi_center_y_mm'].values*(1j)
            # spot_id == -1 ⇒ MCS did not match a real spot to this cobra; the
            # pfi_center_* columns then default to the dot center.  Surface this
            # so callers (e.g. engineer.moveThetaPhi) can stop commanding hidden
            # cobras instead of acting on the dot-center fallback.
            self.cobraInfo['detected'] = (match['spot_id'].values != -1)

            self.logger.info(f'Returing result from matching table ncen={len(positions)} ')
            
        else:
            self.logger.info(f'dbMatching is turned off! THIS HAS TO BE MOTOR MAP RUN!')

            self.cameraName = str(self.actor.models['mcs'].keyVarDict['cameraName'][0])
            self.logger.info(f'Current camera name is {self.cameraName}')
            
            #idx = self.visibleIdx
            # Here we start to process the centroid.  Converting them from pixel to mm
            #fids = butler.Butler().get('fiducials')
            
            fids = self.fiducialsModel
            
            db = opdb.OpDB()
            mcsData = db.query_dataframe('select * from mcs_data where '
                                         f'mcs_frame_id = {frameNum} and spot_id > 0').sort_values(by=['spot_id'])
            teleInfo = db.query_dataframe('select altitude, insrot from mcs_exposure where '
                                          f'mcs_frame_id = {frameNum}')

            if 'rmod' in str(self.cameraName).lower():
                altitude = 90.0
                insrot = 0
                pfiTransform = transformUtils.fromCameraName('usmcs', 
                    altitude=altitude, insrot=insrot,nsigma=0, alphaRot=0)
            else: 
                altitude = teleInfo['altitude'].values[0]
                insrot = teleInfo['insrot'].values[0]
                pfiTransform = transformUtils.fromCameraName(self.cameraName, 
                    altitude=altitude, insrot=insrot,nsigma=0, alphaRot=1)
        
            #outerRingIds = [29, 30, 31, 61, 62, 64, 93, 94, 95, 96]
            #fidsOuterRing = fids[fids.fiducialId.isin(outerRingIds)]

            import mcsActor.mcsRoutines.mcsRoutines as mcsTools

            fidsOuterRing, fidsGood = mcsTools.readFiducialMasks(fids)
            
            pfiTransform.updateTransform(mcsData, fidsOuterRing, matchRadius=8.0, nMatchMin=0.1)

            nsigma = 0
            pfiTransform.nsigma = nsigma
            pfiTransform.alphaRot = 0

            for i in range(2):
                ffid, dist = pfiTransform.updateTransform(mcsData, fids, matchRadius=4.2,nMatchMin=0.1)

            xx , yy = pfiTransform.mcsToPfi(mcsData['mcs_center_x_pix'],mcsData['mcs_center_y_pix'])
            centroids=np.rec.array([xx,yy],formats='float,float',names='x,y')
            
            if tolerance is not None:
                radii = (self.calibModel.L1 + self.calibModel.L2) * (1 + tolerance)
            else:
                radii = None

            if guess is None:
                centers = self.calibModel.centers
            elif len(guess) == self.nCobras:
                centers = guess
            elif len(guess) != self.nCobras:
                raise RuntimeError('len(guess) should be equal to the visible cobras or total cobras')
            else:
                centers = guess

        
            self.logger.info('Running object matching!')
            positions, indexMap = calculus.matchPositions(centroids, guess=centers, dist=radii)
            self.logger.info(f'Total detected spots={len(centroids)} Npos={len(positions)} nguess={len(centers)}')
        return positions

    def getCurrentPositionsUNUSED(self):
        """
        expose and get current cobra positions
        """
        if self.trajectoryMode:
            raise RuntimeError('roundTrip command not available in trajectoryMode mode!')

        pos = np.zeros(self.nCobras, 'complex')
        pos[self.visibleIdx] = self.exposeAndExtractPositions()
        thetas, phis, flags = self.pfi.positionsToAngles(self.allCobras, pos)

        self.cobraInfo['position'] = pos
        self.cobraInfo['thetaAngle'] = thetas[:, 0]
        self.cobraInfo['phiAngle'] = phis[:, 0]

    def moveSteps(self, cobras, thetaSteps, phiSteps, thetaFast=False, phiFast=False,
                  expectedThetas=None, expectedPhis=None, force=False,
                  thetaOntimes=None, phiOntimes=None, nSegments=0,
                  thetaSpeeds=None, phiSpeeds=None, sync=None):
        """
        move cobras by the given steps and update current positions

        parameters:
        expectedThetas, expectedPhis: expected theta, phi angles to move
        force: can move both theta/phi arms even in theta/phi mode
        nSegments: number of moves
        sync: per-cobra syncDtype array from _syncArms for a synchronized move, or None
        """
        if sync is not None:
            if nSegments != 0:
                raise RuntimeError('synchronized moves are not supported for segmented moves')
            if len(sync) != len(cobras):
                raise RuntimeError('number of sync entries must match number of cobras')
        if self.mode == self.thetaMode and np.any(phiSteps != 0) and not force:
            raise RuntimeError('Move phi arms in theta mode!')
        elif self.mode == self.phiMode and np.any(thetaSteps != 0) and not force:
            raise RuntimeError('Move theta arms in phi mode!')
        if np.all(thetaSteps == 0) and np.all(phiSteps == 0):
            self.logger.info('all theta and phi steps are 0, not moving!')
            return

        if nSegments == 0:
            if np.isscalar(thetaSteps):
                thetaSteps = np.full(len(cobras), thetaSteps)
            elif len(thetaSteps) != len(cobras):
                raise RuntimeError("number of theta steps must match number of cobras")
            if np.isscalar(phiSteps):
                phiSteps = np.full(len(cobras), phiSteps)
            elif len(phiSteps) != len(cobras):
                raise RuntimeError("number of phi steps must match number of cobras")
            if thetaOntimes is not None:
                if np.isscalar(thetaOntimes):
                    thetaOntimes = np.full(len(cobras), thetaOntimes)
                elif len(thetaOntimes) != len(cobras):
                    raise RuntimeError("number of thetaOntimes must match number of cobras")
            if phiOntimes is not None:
                if np.isscalar(phiOntimes):
                    phiOntimes = np.full(len(cobras), phiOntimes)
                elif len(phiOntimes) != len(cobras):
                    raise RuntimeError("number of phiOntimes must match number of cobras")
        elif nSegments > 0:
            if np.isscalar(thetaSteps):
                thetaSteps = np.full((nSegments, len(cobras)), thetaSteps)
            elif thetaSteps.shape != (nSegments, len(cobras)):
                raise RuntimeError("number of theta steps must match (nSegments, nCobras)")
            if np.isscalar(phiSteps):
                phiSteps = np.full((nSegments, len(cobras)), phiSteps)
            elif phiSteps.shape != (nSegments, len(cobras)):
                raise RuntimeError("number of phi steps must match (nSegments, nCobras)")
            if thetaOntimes is None:
                raise RuntimeError("thetaOntimes is required for multiple segment moves")
            elif np.isscalar(thetaOntimes):
                thetaOntimes = np.full((nSegments, len(cobras)), thetaOntimes)
            elif thetaOntimes.shape != (nSegments, len(cobras)):
                raise RuntimeError("shape of thetaOntimes must match (nSegments, nCobras)")
            if phiOntimes is None:
                raise RuntimeError("phiOntimes is required for multiple segment moves")
            elif np.isscalar(phiOntimes):
                phiOntimes = np.full((nSegments, len(cobras)), phiOntimes)
            elif phiOntimes.shape != (nSegments, len(cobras)):
                raise RuntimeError("shape of phiOntimes must match (nSegments, nCobras)")
        else:
            raise RuntimeError("nSegments should be positive integer")

        if expectedThetas is None:
            expectedThetas = np.full(len(cobras), np.nan)
        elif len(expectedThetas) != len(cobras):
            raise RuntimeError("number of expected theta angles must match number of cobras")
        if expectedPhis is None:
            expectedPhis = np.full(len(cobras), np.nan)
        elif len(expectedPhis) != len(cobras):
            raise RuntimeError("number of expected phi angles must match number of cobras")

        if isinstance(thetaFast, bool):
            thetaFast = np.full(len(cobras), thetaFast)
        elif len(cobras) != len(thetaFast):
            raise RuntimeError("number of thetaFast must match number of cobras")
        if isinstance(phiFast, bool):
            phiFast = np.full(len(cobras), phiFast)
        elif len(cobras) != len(phiFast):
            raise RuntimeError("number of phiFast must match number of cobras")
        cIds = self._getIndex(cobras)

        # move and expose
        thetaSteps = np.clip(thetaSteps, -10000, 10000)
        phiSteps = np.clip(phiSteps, -6000, 6000)

        if self.trajectoryMode:
            timeStep = self.trajectory.getTimeStep()
            if nSegments == 0:
                thetaT, phiT = calculus.interpolateMoves(cIds, timeStep,
                                                         self.cobraInfo['thetaAngle'][cIds],
                                                         self.cobraInfo['phiAngle'][cIds],
                                                         thetaSteps, phiSteps, thetaFast, phiFast,
                                                         self.calibModel,
                                                         *(() if sync is None else
                                                           (sync['mask'], sync['thetaSpeedRatio'],
                                                            sync['phiSpeedRatio'])))
            else:
                thetaT, phiT = calculus.interpolateSegments(timeStep,
                                                            self.cobraInfo['thetaAngle'][cIds],
                                                            self.cobraInfo['phiAngle'][cIds],
                                                            thetaSteps, phiSteps,
                                                            thetaSpeeds, phiSpeeds)
            self.trajectory.addMovement(cIds, thetaT, phiT)

        if not self.trajectoryMode and self.cam.filePrefix == 'PFAC':
            self.cam.startRecord()
        self.logger.info('Sending step numbers to FPGA for moving cobra.')
        if nSegments == 0:
            self.pfi.moveSteps(cobras, thetaSteps, phiSteps,
                               thetaFast=thetaFast, phiFast=phiFast,
                               thetaOntimes=thetaOntimes, phiOntimes=phiOntimes,
                               trajectoryMode=self.trajectoryMode,
                               **({} if sync is None else
                                  dict(syncMask=sync['mask'],
                                       thetaOntimeFactors=sync['thetaOntimeFactor'],
                                       phiOntimeFactors=sync['phiOntimeFactor'])))
        else:
            for n in range(nSegments):
                
                self.pfi.moveSteps(cobras, thetaSteps[n], phiSteps[n],
                                   thetaOntimes=thetaOntimes[n], phiOntimes=phiOntimes[n],
                                   trajectoryMode=self.trajectoryMode)
        if not self.trajectoryMode and self.cam.filePrefix == 'PFAC':
            self.cam.stopRecord()
        self.logger.info('cobra control FPGA operation done.')
        
        if self.mode == self.thetaMode:
            thetas = self.thetaInfo['angle'] + self.thetaInfo['ccwHome']
            thetas[cIds] += expectedThetas
            L1 = np.abs(self.cobraInfo['position'] - self.thetaInfo['center'])
            targets = self.thetaInfo['center'] + L1 * np.exp(thetas * 1j)
        elif self.mode == self.phiMode:
            phis = self.phiInfo['angle'] + self.phiInfo['ccwHome']
            phis[cIds] += expectedPhis
            L2 = np.abs(self.cobraInfo['position'] - self.phiInfo['center'])
            targets = self.phiInfo['center'] + L2 * np.exp(phis * 1j)
        else:
            thetas = np.copy(self.cobraInfo['thetaAngle'])
            phis = np.copy(self.cobraInfo['phiAngle'])
            thetas[cIds] += expectedThetas
            phis[cIds] += expectedPhis
            targets = self.pfi.anglesToPositions(self.allCobras, thetas, phis)

        invalid = np.isnan(targets)
        if self.mode == self.thetaMode and self.thetaInfoIsValid:
            targets[invalid] = self.thetaInfo['center'][invalid]
        elif self.mode == self.phiMode and self.phiInfoIsValid:
            targets[invalid] = self.phiInfo['center'][invalid]

        invalid = np.isnan(targets)
        targets[invalid] = self.calibModel.centers[invalid]

        pos = np.zeros(self.nCobras, 'complex')
        if self.trajectoryMode:
            pos[self.visibleIdx] = targets[self.visibleIdx]
        else:
            #pos[self.visibleIdx] = self.exposeAndExtractPositions(guess=targets[self.visibleIdx])
            self.logger.info('Asking for MCS exposure for spots after moving.')
            pos[self.visibleIdx] = self.exposeAndExtractPositions(dbMatch=True)[self.visibleIdx]

            #np.save('/tmp/cobraCharmer_pos',pos)
        # update status
        thetas, phis, flags = self.pfi.positionsToAngles(self.allCobras, pos)
        for c_i in range(len(cobras)):
            cId = cIds[c_i]
            if nSegments == 0:
                tSteps = thetaSteps[c_i]
                pSteps = phiSteps[c_i]
            else:
                tSteps = np.sum(thetaSteps[:,c_i])
                pSteps = np.sum(phiSteps[:,c_i])

            self.cobraInfo['position'][cId] = pos[cId]
            # An undetected cobra is reported at its dot centre rather than as a NaN, so
            # the position is finite and the move it implies is fiction.  Nothing may be
            # learned from it.
            measured = self.cobraInfo['detected'][cId]
            self.moveInfo['thetaSteps'][cId] = tSteps
            self.moveInfo['phiSteps'][cId] = pSteps
            self.moveInfo['expectedTheta'][cId] = expectedThetas[c_i]
            self.moveInfo['expectedPhi'][cId] = expectedPhis[c_i]
            self.moveInfo['thetaFast'][cId] = thetaFast[c_i]
            self.moveInfo['phiFast'][cId] = phiFast[c_i]
            if tSteps == 0:
                self.moveInfo['thetaOntime'][cId] = 0
            elif nSegments == 0:
                self.moveInfo['thetaOntime'][cId] = cobras[c_i].p.pulses[0] / 1000
            else:
                tOn = thetaOntimes[:,c_i]
                self.moveInfo['thetaOntime'][cId] = np.average(tOn[np.nonzero(tOn)])
            if pSteps == 0:
                self.moveInfo['phiOntime'][cId] = 0
            elif nSegments == 0:
                self.moveInfo['phiOntime'][cId] = cobras[c_i].p.pulses[1] / 1000
            else:
                pOn = phiOntimes[:,c_i]
                self.moveInfo['phiOntime'][cId] = np.average(pOn[np.nonzero(pOn)])

            # check theta/phi solution
            if flags[cId, 0] & self.pfi.SOLUTION_OK != 0:
                theta = thetas[cId, 0]
            elif flags[cId, 0] & self.pfi.TOO_FAR_FROM_CENTER != 0:
                self.logger.warning(f'Cobra#{cId+1} is too far from center')
                theta = thetas[cId, 0]
            #elif flags[cId, 0] & self.pfi.TOO_CLOSE_TO_CENTER != 0:
            else:
                self.logger.warning(f'Cobra#{cId+1} is too close to center')
                theta = self.cobraInfo['thetaAngle'][cId] + expectedThetas[c_i]
            phi = phis[cId, 0]

            #self.logger.info(f'print {theta}')
            if not np.isnan(theta):
                angle = calculus.unwrappedAngle(theta, tSteps, self.cobraInfo['thetaAngle'][cId],
                                                self.cobraInfo['thetaAngle'][cId] + expectedThetas[c_i])
                self.moveInfo['movedTheta'][cId] = angle - self.cobraInfo['thetaAngle'][cId]
                self.moveInfo['movedPhi'][cId] = phi - self.cobraInfo['phiAngle'][cId]
                self.cobraInfo['thetaAngle'][cId] = angle
                self.cobraInfo['phiAngle'][cId] = phi

                if self.mode == self.normalMode and measured:
                    # A motor slowed or sped up for a synchronized move ran at an on-time
                    # the speed model extrapolated to; its error is the model's, not the
                    # scale's.
                    if sync is None or sync['thetaSpeedRatio'][c_i] == 1:
                        self._learnOntimeScale(cobras[c_i], cId, 'theta', expectedThetas[c_i], tSteps,
                                               np.abs(pos[cId] - self.calibModel.centers[cId]))
                    if sync is None or sync['phiSpeedRatio'][c_i] == 1:
                        self._learnOntimeScale(cobras[c_i], cId, 'phi', expectedPhis[c_i], pSteps,
                                               self.calibModel.L2[cId])
            else:
                self.cobraInfo['thetaAngle'][cId] = np.nan
                self.cobraInfo['phiAngle'][cId] = np.nan
                self.moveInfo['movedTheta'][cId] = np.nan
                self.moveInfo['movedPhi'][cId] = np.nan

            if self.mode == self.thetaMode and self.thetaInfoIsValid:
                angle = np.angle(pos[cId] - self.thetaInfo['center'][cId]) - self.thetaInfo['ccwHome'][cId]
                angle = calculus.unwrappedAngle(angle, tSteps, self.thetaInfo['angle'][cId],
                                                self.thetaInfo['angle'][cId] + expectedThetas[c_i])
                self.moveInfo['movedTheta'][cId] = angle - self.thetaInfo['angle'][cId]
                self.moveInfo['movedPhi'][cId] = 0
                self.thetaInfo['angle'][cId] = angle

                if measured:
                    self._learnOntimeScale(cobras[c_i], cId, 'theta', expectedThetas[c_i], tSteps,
                                           np.abs(pos[cId] - self.thetaInfo['center'][cId]))

            elif self.mode == self.phiMode and self.phiInfoIsValid:
                angle = np.angle(pos[cId] - self.phiInfo['center'][cId]) - self.phiInfo['ccwHome'][cId]
                angle = (angle + np.pi/2) % (np.pi*2) - np.pi/2
                self.moveInfo['movedTheta'][cId] = 0
                self.moveInfo['movedPhi'][cId] = angle - self.phiInfo['angle'][cId]
                self.phiInfo['angle'][cId] = angle

                if measured:
                    self._learnOntimeScale(cobras[c_i], cId, 'phi', expectedPhis[c_i], pSteps,
                                           np.abs(pos[cId] - self.phiInfo['center'][cId]))

    def _learnOntimeScale(self, cobra, cId, motor, expected, steps, armRadius):
        """ Learn an on-time scale for one motor from the move just measured.

        Reads the moved angle and commanded on-time from self.moveInfo, so it must be
        called after the move's moveInfo is filled in.  Does nothing unless scaling is on
        for this cobra and motor, the move had enough steps, and both angles are known.

        Args
        ----
        cobra : `func.Cobra`
        cId : int
            Cobra index into the calibration product.
        motor : {'theta', 'phi'}
        expected : float
            The angle the motor map predicted, radians.
        steps : int
            Steps commanded for this motor.
        armRadius : float
            Distance from the rotation centre to the measured spot, for turning
            positionNoise into an angle noise in 'adaptive' mode.
        """
        if motor == 'theta':
            enabled, minSteps = self.thetaScaling[cId], self.minThetaStepsForScaling
            scaleFactor, model = self.thetaScaleFactor, self.thetaModel
        else:
            enabled, minSteps = self.phiScaling[cId], self.minPhiStepsForScaling
            scaleFactor, model = self.phiScaleFactor, self.phiModel
        if not (self.useScaling and enabled) or abs(steps) <= minSteps:
            return

        moved = self.moveInfo[f'moved{motor.capitalize()}'][cId]
        if not (np.isfinite(expected) and np.isfinite(moved)) or moved == 0:
            return
        if expected / moved < 0:
            self.logger.warning(f'{motor} scale negative: Cobra#{cId+1}, steps:{steps}, '
                                f'expected:{expected:0.4f}, moved:{moved:0.4f}')
            return

        angleNoise = self.positionNoise / armRadius if armRadius > 0 else np.inf
        scale = calculus.ontimeCorrection(expected, moved, mode=self.scalingMode,
                                          scaleFactor=scaleFactor,
                                          ontime=self.moveInfo[f'{motor}Ontime'][cId],
                                          speedModel=model, angleNoise=angleNoise,
                                          speedPrior=self.speedPrior)
        if scale is not None:
            direction = 'cw' if expected > 0 else 'ccw'
            self.pfi.scaleMotorOntime(cobra, motor, direction, scale)

    def moveDeltaAngles(self, cobras, thetaAngles=None, phiAngles=None, thetaFast=False, phiFast=False,
                        sync=False):
        """ move cobras by the given amount of theta and phi angles

        sync: bool, or per-cobra bools: run each cobra's two motors in step (see _syncArms), so that a move whose
            theta and phi deltas keep the tip on a line follows that line.  Not
            supported in constant speed mode.
        """
        if np.any(sync) and self.constantSpeedMode:
            raise RuntimeError('synchronized moves are not supported in constant speed mode')
        if self.constantSpeedMode:
            if self.mmThetaSlow is None or self.mmPhiSlow is None:
                raise RuntimeError('Please slow set on-time maps first!')
            if self.mmTheta is None or self.mmPhi is None:
                raise RuntimeError('Please set on-time maps first!')
        if np.all(self.cobraInfo['position'] == 0.0):
            raise RuntimeError('Last position is unkown! Run moveToHome or setCurrentAngles')

        if self.mode == self.thetaMode:
            if phiAngles is not None:
                raise RuntimeError('Move phi arms in theta mode!')
            if not self.thetaInfoIsValid:
                raise RuntimeError('Please set theta geometry first!')
        elif self.mode == self.phiMode:
            if thetaAngles is not None:
                raise RuntimeError('Move theta arms in phi mode!')
            if not self.phiInfoIsValid:
                raise RuntimeError('Please set phi geometry first!')
        if thetaAngles is None and phiAngles is None:
            self.logger.info('both theta and phi angles are None, not moving!')
            return

        if thetaAngles is not None:
            if np.isscalar(thetaAngles):
                thetaAngles = np.full(len(cobras), thetaAngles)
            elif len(thetaAngles) != len(cobras):
                raise RuntimeError("number of theta angles must match number of cobras")
        else:
            thetaAngles = np.zeros(len(cobras))
        if phiAngles is not None:
            if np.isscalar(phiAngles):
                phiAngles = np.full(len(cobras), phiAngles)
            elif len(phiAngles) != len(cobras):
                raise RuntimeError("number of phi angles must match number of cobras")
        else:
            phiAngles = np.zeros(len(cobras))

        if isinstance(thetaFast, bool):
            thetaFast = np.full(len(cobras), thetaFast)
        elif len(cobras) != len(thetaFast):
            raise RuntimeError("number of thetaFast must match number of cobras")
        if isinstance(phiFast, bool):
            phiFast = np.full(len(cobras), phiFast)
        elif len(cobras) != len(phiFast):
            raise RuntimeError("number of phiFast must match number of cobras")

        # calculate steps
        fromTheta = np.zeros(len(cobras), 'float')
        fromPhi = np.zeros(len(cobras), 'float')
        cIds = self._getIndex(cobras)

        # get last theta/phi angles
        if self.mode == self.thetaMode:
            badFromThetaIdx = cIds[np.isnan(self.thetaInfo['angle'][cIds])]
            if len(badFromThetaIdx) > 0:
                self.logger.warning(f'Last theta angle is unknown: {badFromThetaIdx}')

            fromPhi[:] = 0
            for c_i in range(len(cobras)):
                cId = cIds[c_i]
                fromTheta[c_i] = self.thetaInfo['angle'][cId]
                if np.isnan(fromTheta[c_i]):
                    # well, assume in the CCW or CW hard stop to calculate steps
                    if thetaAngles[c_i] >= 0:
                        fromTheta[c_i] = 0
                    else:
                        fromTheta[c_i] = (self.calibModel.tht1[cId] - self.calibModel.tht0[cId] + np.pi) % (np.pi*2) + np.pi

        elif self.mode == self.phiMode:
            badFromPhiIdx = cIds[np.isnan(self.phiInfo['angle'][cIds])]
            if len(badFromPhiIdx) > 0:
                self.logger.warning(f'Last phi angle is unknown: {badFromPhiIdx}')

            fromTheta[:] = 0
            fromPhi[:] = self.phiInfo['angle'][cIds]
            for c_i in range(len(cobras)):
                cId = cIds[c_i]
                fromPhi[c_i] = self.phiInfo['angle'][cId]
                if np.isnan(fromPhi[c_i]):
                    # well, assume in the CCW or CW hard stop to calculate steps
                    if phiAngles[c_i] >= 0:
                        fromPhi[c_i] = 0
                    else:
                        fromPhi[c_i] = (self.calibModel.phiOut[cId] - self.calibModel.phiIn[cId]) % (np.pi*2)

        else:
            # normal mode
            badFromThetaIdx = cIds[np.isnan(self.cobraInfo['thetaAngle'][cIds])]
            if len(badFromThetaIdx) > 0:
                self.logger.warning(f'Last theta angle is unknown: {badFromThetaIdx}')
            badFromPhiIdx = cIds[np.isnan(self.cobraInfo['phiAngle'][cIds])]
            if len(badFromPhiIdx) > 0:
                self.logger.warning(f'Last phi angle is unknown: {badFromPhiIdx}')

            for c_i in range(len(cobras)):
                cId = cIds[c_i]

                fromTheta[c_i] = self.cobraInfo['thetaAngle'][cId]
                if np.isnan(fromTheta[c_i]):
                    # well, assume in the CCW or CW hard stop to calculate steps
                    if thetaAngles[c_i] >= 0:
                        fromTheta[c_i] = 0
                    else:
                        fromTheta[c_i] = (self.calibModel.tht1[cId] - self.calibModel.tht0[cId] + np.pi) % (np.pi*2) + np.pi

                fromPhi[c_i] = self.cobraInfo['phiAngle'][cId]
                if np.isnan(fromPhi[c_i]):
                    # well, assume in the CCW or CW hard stop to calculate steps
                    if phiAngles[c_i] >= 0:
                        fromPhi[c_i] = 0
                    else:
                        fromPhi[c_i] = (self.calibModel.phiOut[cId] - self.calibModel.phiIn[cId]) % (np.pi*2)

        if not self.constantSpeedMode:
            # calculate steps
            thetaSteps = np.zeros(len(cobras))
            phiSteps = np.zeros(len(cobras))
            for c_i in range(len(cobras)):
                thetaSteps[c_i], phiSteps[c_i], thetaAngles[c_i], phiAngles[c_i] = \
                    calculus.calculateSteps(cIds[c_i], self.maxTotalSteps, thetaAngles[c_i], phiAngles[c_i],
                                            fromTheta[c_i], fromPhi[c_i], thetaFast[c_i], phiFast[c_i], self.calibModel)

            syncInfo = None
            if np.any(sync):
                only = np.broadcast_to(np.asarray(sync, dtype=bool), (len(cobras),))
                syncInfo = self._syncArms(cIds, thetaSteps, phiSteps, thetaFast, phiFast, only=only)

            # send move command
            self.logger.info(f'Finished converting angle to steps, sending command to moveSteps (constantOntime).')
            self.moveSteps(cobras, thetaSteps, phiSteps, thetaFast, phiFast, thetaAngles, phiAngles,
                           sync=syncInfo)

        else:
            # determine the maximum number of required segments
            nSegments = 0
            for c_i in range(len(cobras)):
                cId = cIds[c_i]
                _mmTheta = self.mmTheta[cId] if thetaFast[c_i] else self.mmThetaSlow[cId]
                _mmPhi = self.mmPhi[cId] if phiFast[c_i] else self.mmPhiSlow[cId]
                
                self.logger.warning(f'''Calulate theta arm {c_i}/{len(cobras)}, {thetaAngles[c_i]}, 
                    {fromTheta[c_i]} {self.maxStepsPerSeg}''')
                
                n = calculus.calNSegments(thetaAngles[c_i], fromTheta[c_i], _mmTheta, self.maxStepsPerSeg)
                if nSegments < n:
                    nSegments = n

                self.logger.warning(f'''Calulate phi arm {c_i}/{len(cobras)}, {phiAngles[c_i]}, 
                    {fromPhi[c_i]} {self.maxStepsPerSeg}''')
                
                n = calculus.calNSegments(phiAngles[c_i], fromPhi[c_i], _mmPhi, self.maxStepsPerSeg)
                if nSegments < n:
                    nSegments = n

            if nSegments > self.maxSegments:
                nSegments = self.maxSegments
            thetaOntimes = np.zeros((nSegments, len(cIds)), float)
            phiOntimes = np.zeros((nSegments, len(cIds)), float)
            thetaSteps = np.zeros((nSegments, len(cIds)), int)
            phiSteps = np.zeros((nSegments, len(cIds)), int)
            thetaSpeeds = np.zeros((nSegments, len(cIds)), float)
            phiSpeeds = np.zeros((nSegments, len(cIds)), float)

            for c_i in range(len(cobras)):
                cId = cIds[c_i]
                phiOffset = self.calibModel.phiIn[cId] + np.pi
                _mmTheta = self.mmTheta[cId] if thetaFast[c_i] else self.mmThetaSlow[cId]
                _mmPhi = self.mmPhi[cId] if phiFast[c_i] else self.mmPhiSlow[cId]

                thetaSteps[:,c_i], phiSteps[:,c_i], thetaOntimes[:,c_i], phiOntimes[:,c_i], \
                    thetaAngles[c_i], phiAngles[c_i], thetaSpeeds[:,c_i], phiSpeeds[:,c_i] = \
                    calculus.calMoveSegments(thetaAngles[c_i], phiAngles[c_i], fromTheta[c_i], fromPhi[c_i],
                                             _mmTheta, _mmPhi, self.maxStepsPerSeg, nSegments, phiOffset)

            dataPath = self.runManager.dataDir
            nowSecond = int(time.time())
            segmentsDtype = np.dtype([('thetaSteps', 'i2'), ('thetaOntimes', 'f4'), ('thetaSpeeds', 'f4'), (
                                       'phiSteps', 'i2'), ('phiOntimes', 'f4'), ('phiSpeeds', 'f4')])
            segments = np.empty((nSegments, len(cIds)), dtype=segmentsDtype)
            segments['thetaSteps'] = thetaSteps
            segments['thetaOntimes'] = thetaOntimes
            segments['thetaSpeeds'] = thetaSpeeds
            segments['phiSteps'] = phiSteps
            segments['phiOntimes'] = phiOntimes
            segments['phiSpeeds'] = phiSpeeds
            np.savez(dataPath / f'segments_{nowSecond}', idx=cIds, segs=segments)

            self.logger.info(f'Finished converting angle to steps, sending command to moveSteps.')
            self.moveSteps(cobras, thetaSteps, phiSteps, thetaFast, phiFast, thetaAngles, phiAngles, False, thetaOntimes, phiOntimes, nSegments, thetaSpeeds, phiSpeeds)

        return self.moveInfo['movedTheta'][cIds], self.moveInfo['movedPhi'][cIds]

    def _syncArms(self, cIds, thetaSteps, phiSteps, thetaFast, phiFast, only=None):
        """ Make each cobra's theta and phi motors run in step; modifies the step arrays.

        A motor with n steps and one with N > n steps, r = n/N, are both given the same
        step count N' = N * g with g = r**syncBalance: the motor with more steps is sped
        up by 1/g and the one with fewer slowed to r/g, each through its SpeedModel's
        on-time, so both still cover their angles.  Started together, both motors then
        cover the same fraction of their angles at every moment: when the deltas are
        chosen to keep the tip on a line (theta turning half of phi, the other way, for
        equal arms) the tip follows that line instead of the default early/late timing's
        detour.

        syncBalance 0 only slows the motor with fewer steps; 0.5 (the default) shares
        the change, sqrt(r) each way, which keeps the slowed motor further above the
        on-times where it stalls and shortens the move.  Where the faster motor would
        need more than the maximum on-time it is sped up only to that maximum and the
        other is slowed the rest of the way.

        A cobra is left to the usual timing when one motor does not move, or when the
        slowed motor would need an on-time below minSyncOntime.

        The speeds are computed against the motor maps at the on-time PFI.moveSteps
        would command, extrapolated along the SpeedModel, so the tracking is only as
        good as those: a motor whose speed varies along its angle leaves the line by
        the same amount.

        Args
        ----
        cIds : int array
            Cobra indices into the calibration product.
        thetaSteps, phiSteps : arrays
            Steps for each cobra at the usual speed.  Replaced in place for synced cobras.
        thetaFast, phiFast : bool arrays
            Fast or slow motor maps.
        only : bool array, optional
            Sync only these cobras; the others keep the usual timing.

        Returns
        -------
        A syncDtype array, one entry per cobra.
        """
        sync = np.zeros(len(cIds), dtype=self.syncDtype)
        sync['thetaOntimeFactor'] = 1.0
        sync['phiOntimeFactor'] = 1.0
        sync['thetaSpeedRatio'] = 1.0
        sync['phiSpeedRatio'] = 1.0
        models = dict(theta=self.thetaModel, phi=self.phiModel)
        maxOntimes = dict(theta=self.pfi.maxThetaOntime, phi=self.pfi.maxPhiOntime)

        def ontimeFor(motor, ontime, speedRatio):
            model = models[motor]
            return model.toOntime(model.toSpeed(ontime) * speedRatio)

        for c_i, cId in enumerate(cIds):
            if only is not None and not only[c_i]:
                continue
            nTheta, nPhi = abs(int(thetaSteps[c_i])), abs(int(phiSteps[c_i]))
            if nTheta == 0 or nPhi == 0:
                continue
            if nTheta == nPhi:
                sync['mask'][c_i] = True
                continue

            if nTheta < nPhi:
                (slow, slowSteps, slowFast), (fast, fastSteps, fastFast) = \
                    ('theta', thetaSteps, thetaFast[c_i]), ('phi', phiSteps, phiFast[c_i])
            else:
                (slow, slowSteps, slowFast), (fast, fastSteps, fastFast) = \
                    ('phi', phiSteps, phiFast[c_i]), ('theta', thetaSteps, thetaFast[c_i])
            nSlow, nFast = abs(int(slowSteps[c_i])), abs(int(fastSteps[c_i]))
            slowOntime = self.pfi.effectiveOntime(cId, slow, 'cw' if slowSteps[c_i] > 0 else 'ccw', slowFast)
            fastOntime = self.pfi.effectiveOntime(cId, fast, 'cw' if fastSteps[c_i] > 0 else 'ccw', fastFast)

            # the shared step count, no fewer than the slow motor's own
            nSteps = max(nSlow, int(round(nFast * (nSlow / nFast) ** self.syncBalance)))
            fastRatio = nFast / nSteps
            fastNew = ontimeFor(fast, fastOntime, fastRatio) if fastRatio > 1 else fastOntime
            if not np.isfinite(fastNew) or fastNew > maxOntimes[fast]:
                # as fast as the maximum on-time allows, the slow motor makes up the rest
                fastNew = maxOntimes[fast]
                model = models[fast]
                speedUp = model.toSpeed(fastNew) / model.toSpeed(fastOntime)
                nSteps = max(nSlow, min(nFast, int(np.ceil(nFast / speedUp)))) if speedUp > 1 else nFast
                fastRatio = nFast / nSteps
                fastNew = ontimeFor(fast, fastOntime, fastRatio) if fastRatio > 1 else fastOntime
            slowRatio = nSlow / nSteps
            slowNew = ontimeFor(slow, slowOntime, slowRatio) if slowRatio < 1 else slowOntime

            if not (np.isfinite(fastNew) and np.isfinite(slowNew) and slowNew > 0
                    and fastNew <= maxOntimes[fast] * (1 + 1e-9)):
                self.logger.warning(f'Cobra#{cId+1}: cannot run {slow} at {slowRatio:0.2f} and '
                                    f'{fast} at {fastRatio:0.2f} of their speeds, not synced')
                continue
            if slowNew < self.minSyncOntime:
                continue
            sync[f'{slow}OntimeFactor'][c_i] = slowNew / slowOntime
            sync[f'{slow}SpeedRatio'][c_i] = slowRatio
            sync[f'{fast}OntimeFactor'][c_i] = fastNew / fastOntime
            sync[f'{fast}SpeedRatio'][c_i] = fastRatio
            slowSteps[c_i] = np.sign(slowSteps[c_i]) * nSteps
            fastSteps[c_i] = np.sign(fastSteps[c_i]) * nSteps
            sync['mask'][c_i] = True

        self.logger.info(f'Synchronized {sync["mask"].sum()} of {len(cIds)} cobras')
        return sync

    def moveToAngles(self, cobras, thetaAngles=None, phiAngles=None, thetaFast=False, phiFast=False, local=True,
                     sync=False):
        """ move cobras to the given theta and phi angles
            If local is True, both theta and phi angles are measured from CCW hard stops,
            otherwise theta angles are in global coordinate and phi angles are
            measured from the phi arms.
            sync: run each cobra's two motors in step; see moveDeltaAngles.
        """
        if self.mode == self.thetaMode and phiAngles is not None:
            raise RuntimeError('Move phi arms in theta mode!')
        elif self.mode == self.phiMode and thetaAngles is not None:
            raise RuntimeError('Move theta arms in phi mode!')
        if thetaAngles is None and phiAngles is None:
            self.logger.info('both theta and phi angles are None, not moving!')
            return
        if not local and self.mode != self.normalMode:
            raise RuntimeError('In theta/phi mode (local) must be True!')

        if thetaAngles is not None:
            if np.isscalar(thetaAngles):
                thetaAngles = np.full(len(cobras), thetaAngles)
            elif len(thetaAngles) != len(cobras):
                raise RuntimeError("number of theta angles must match number of cobras")
        if phiAngles is not None:
            if np.isscalar(phiAngles):
                phiAngles = np.full(len(cobras), phiAngles)
            elif len(phiAngles) != len(cobras):
                raise RuntimeError("number of phi angles must match number of cobras")

        # calculate theta and phi moving amount
        cIds = self._getIndex(cobras)

        if thetaAngles is not None:
            if not local:
                toTheta = (thetaAngles - self.calibModel.tht0[cIds]) % (np.pi*2)
            else:
                toTheta = thetaAngles

            if self.mode == self.thetaMode:
                fromTheta = self.thetaInfo['angle'][cIds]
            else:
                fromTheta = self.cobraInfo['thetaAngle'][cIds]

            deltaTheta = toTheta - fromTheta
            badThetaIdx = np.where(np.isnan(deltaTheta))[0]
            if len(badThetaIdx) > 0:
                self.logger.warning(f'Last theta angle is unknown, not moving: {cIds[badThetaIdx]}')
                deltaTheta[badThetaIdx] = 0
        else:
            deltaTheta = None

        if phiAngles is not None:
            if not local:
                toPhi = phiAngles - self.calibModel.phiIn[cIds] - np.pi
            else:
                toPhi = phiAngles

            if self.mode == self.phiMode:
                fromPhi = self.phiInfo['angle'][cIds]
            else:
                fromPhi = self.cobraInfo['phiAngle'][cIds]

            deltaPhi = toPhi - fromPhi
            badPhiIdx = np.where(np.isnan(deltaPhi))[0]
            if len(badPhiIdx) > 0:
                self.logger.warning(f'Last phi angle is unknown, not moving: {cIds[badPhiIdx]}')
                deltaPhi[badPhiIdx] = 0
        else:
            deltaPhi = None

        # send the command
        self.logger.info(f'Moving deltaTheta = {deltaTheta}')
        self.logger.info(f'Moving deltaPhi = {deltaPhi}')
        self.moveDeltaAngles(cobras, deltaTheta, deltaPhi, thetaFast, phiFast, sync=sync)
        if local:
            if self.mode == self.thetaMode:
                return self.thetaInfo['angle'][cIds], np.zeros(len(cobras))
            elif self.mode == self.phiMode:
                return np.zeros(len(cobras)), self.phiInfo['angle'][cIds]
            else:
                return self.cobraInfo['thetaAngle'][cIds], self.cobraInfo['phiAngle'][cIds]
        else:
            return ((self.cobraInfo['thetaAngle'][cIds] + self.calibModel.tht0[cIds]) % (np.pi*2),
                    self.cobraInfo['phiAngle'][cIds] + self.calibModel.phiIn[cIds] + np.pi)

    def moveToPosition(self, cobras, positions, thetaFast=False, phiFast=False):
        """ move cobras to the given positions """
        if self.mode != self.normalMode:
            raise RuntimeError('Please switch to normal mode first!')
        if len(positions) != len(cobras):
            raise RuntimeError("number of positions must match number of cobras")

        thetas, phis, flags = self.pfi.positionsToAngles(cobras, positions)
        valid = (flags[:,0] & self.pfi.SOLUTION_OK) != 0
        if not np.all(valid):
            raise RuntimeError(f"Given positions are invalid: {np.where(valid)[0]}")
        self.moveToAngles(cobras, thetas[:,0], phis[:,0], thetaFast, phiFast)

        cIds = self._getIndex(cobras)
        return self.moveInfo['position'][cIds]

    def moveToHome(self, cobras, thetaEnable=False, phiEnable=False, thetaCCW=True, noMCS=False):
        """ move arms to hard stop positions """
        if not thetaEnable and not phiEnable:
            self.logger.info('Both arms are disabled, ignore the command')
            return

        if thetaEnable:
            if self.mode == self.phiMode:
                raise RuntimeError('Home theta arms in phi mode!')
            if thetaCCW:
                thetaSteps = -self.thetaHomeSteps
            else:
                thetaSteps = self.thetaHomeSteps
        else:
            thetaSteps = 0

        if phiEnable:
            if self.mode == self.thetaMode:
                raise RuntimeError('Home phi arms in theta mode!')
            phiSteps = -self.phiHomeSteps
        else:
            phiSteps = 0

        cIds = self._getIndex(cobras)

        # move cobras and update information
        self.logger.info(f'home cobras: theta={thetaSteps}, phi={phiSteps}')
        if self.trajectoryMode:
            if thetaEnable:
                if thetaCCW:
                    thetas = np.zeros(len(cobras))
                else:
                    thetas = ((self.calibModel.tht1[cIds] - self.calibModel.tht0[cIds] + np.pi)
                              % (np.pi*2) + np.pi)
            else:
                thetas = self.cobraInfo['thetaAngle'][cIds]
            if phiEnable:
                phis = np.zeros(len(cobras))
            else:
                phis = self.cobraInfo['phiAngle'][cIds]
            self.cobraInfo['position'][cIds] = self.pfi.anglesToPositions(cobras, thetas, phis)

        else:
            self.pfi.moveAllSteps(cobras, thetaSteps, phiSteps, thetaFast=True, phiFast=True)
            # update current positions
            # Here we need to think about how to deal with it. 
            # There are dots, so we may wanto to skip this
            if noMCS is True:
                self.logger.info('noMCS flag is passed, set angles instead of exposure.')
                if thetaEnable:
                    thetaHome = targetValidation.thetaRange(self.calibModel)[cIds]
                else:
                    thetaHome = None
                if phiEnable:
                    phiHome = 0
                else:
                    phiHome = None

                self.setCurrentAngles(self.allCobras[cIds],
                                      thetaAngles=thetaHome, 
                                      phiAngles=phiHome)
            else:
                self.cobraInfo['position'][self.visibleIdx] = self.exposeAndExtractPositions(dbMatch = True)[self.visibleIdx]

        diff = None

        if thetaEnable:
            if thetaCCW:
                thetas = np.zeros(len(cobras))
            else:
                thetas = (self.calibModel.tht1[cIds] - self.calibModel.tht0[cIds] + np.pi) % (np.pi*2) + np.pi
            self.cobraInfo['thetaAngle'][cIds] = thetas
            if self.mode == self.thetaMode and self.thetaInfoIsValid:
                thetas2 = (np.angle(self.cobraInfo['position'] - self.thetaInfo['center'])
                           - self.thetaInfo['ccwHome'])[cIds]
                if thetaCCW:
                    self.thetaInfo['angle'][cIds] = (thetas2 + np.pi) % (np.pi*2) - np.pi
                    diff = self.thetaInfo['angle'][cIds]
                else:
                    self.thetaInfo['angle'][cIds] = (thetas2 + np.pi) % (np.pi*2) + np.pi
                    diff = calculus.diffAngle(self.thetaInfo['angle'],
                                              self.thetaInfo['cwHome'] - self.thetaInfo['ccwHome'])[cIds]
        else:
            thetas = self.cobraInfo['thetaAngle'][cIds]

        if phiEnable:
            phis = np.zeros(len(cobras))
            self.cobraInfo['phiAngle'][cIds] = phis
            if self.mode == self.phiMode and self.phiInfoIsValid:
                diff = calculus.diffAngle(np.angle(self.cobraInfo['position'] - self.phiInfo['center']),
                                          self.phiInfo['ccwHome'])[cIds]
                self.phiInfo['angle'][cIds] = diff
        else:
            phis = self.cobraInfo['phiAngle'][cIds]

        if self.mode == self.normalMode and thetaEnable and phiEnable:
            diff = np.abs(self.cobraInfo['position'][cIds] - self.pfi.anglesToPositions(cobras, thetas,
                                                                                        phis))

        return diff

    def setCurrentAngles(self, cobras, thetaAngles=None, phiAngles=None):
        """ set current theta and phi angles """
        if thetaAngles is not None:
            if np.isscalar(thetaAngles):
                thetaAngles = np.full(len(cobras), thetaAngles)
            elif len(thetaAngles) != len(cobras):
                raise RuntimeError("number of theta angles must match number of cobras")
        elif self.mode != self.phiMode:
            raise RuntimeError('Missing theta angles parameter!')

        if phiAngles is not None:
            if np.isscalar(phiAngles):
                phiAngles = np.full(len(cobras), phiAngles)
            elif len(phiAngles) != len(cobras):
                raise RuntimeError("number of phi angles must match number of cobras")
        elif self.mode != self.thetaMode:
            raise RuntimeError('Missing phi angles parameter!')

        cIds = self._getIndex(cobras)
        if self.mode == self.thetaMode:
            self.thetaInfo['angle'][cIds] = thetaAngles
        elif self.mode == self.phiMode:
            self.phiInfo['angle'][cIds] = phiAngles
        else:
            self.cobraInfo['thetaAngle'][cIds] = thetaAngles
            self.cobraInfo['phiAngle'][cIds] = phiAngles
        if thetaAngles is not None and phiAngles is not None:
            self.cobraInfo['position'][cIds] = self.pfi.anglesToPositions(cobras, thetaAngles, phiAngles)

    def setPhiGeometryFromRun(self, geometryRun, angle=0, onlyIfClear=True):
        """ set current phi center and hard stops """
        if onlyIfClear and self.phiInfoIsValid:
            return
        if isinstance(geometryRun, str):
            geometryRun = pathlib.Path(geometryRun)

        center = np.load(geometryRun / 'data' / 'phiCenter.npy')
        phiFW = np.load(geometryRun / 'data' / 'phiFW.npy')
        phiRV = np.load(geometryRun / 'data' / 'phiRV.npy')
        angRV = np.load(geometryRun / 'data' / 'phiAngRV.npy')

        cwHome = np.zeros(self.nCobras)
        ccwHome = np.zeros(self.nCobras)
        for m in range(self.nCobras):
            maxR = 0
            maxIdx = 0
            for n in range(phiFW.shape[1]):
                ccwH = np.angle(phiFW[m,n,0] - center[m])
                cwH = np.angle(phiRV[m,n,0] - center[m])
                curR = (cwH - ccwH) % (np.pi*2)
                if curR > maxR:
                    maxR = curR
                    maxIdx = n
            if self.phiInfoIsValid:
                lastR = (self.phiInfo['cwHome'][m] - self.phiInfo['ccwHome'][m]) % (np.pi*2)
            else:
                lastR = 0
            if curR >= lastR:
                ccwHome[m] = np.angle(phiFW[m,maxIdx,0] - center[m]) % (np.pi*2)
                cwHome[m] = np.angle(phiRV[m,maxIdx,0] - center[m]) % (np.pi*2)
            else:
                ccwHome[m] = self.phiInfo['ccwHome'][m]
                cwHome[m] = self.phiInfo['cwHome'][m]
                center[m] = self.phiInfo['center'][m]

        self.phiInfo['center'] = center
        self.phiInfo['ccwHome'] = ccwHome
        self.phiInfo['cwHome'] = cwHome
        self.phiInfo['angle'] = angle

        dAng = (self.phiInfo['cwHome'] - self.phiInfo['ccwHome']) % (np.pi*2)
        stopped = np.where(dAng < np.deg2rad(180.0))[0]
        if len(stopped) > 0:
            self.logger.error(f"phi ranges for cobras {stopped+1} are too small: "
                              f"CW={np.rad2deg(self.phiInfo['cwHome'][stopped])} "
                              f"CCW={np.rad2deg(self.phiInfo['ccwHome'][stopped])}")
            self.logger.error(f"     ranges={np.round(np.rad2deg(dAng[stopped]), 2)}")

        if not self.phiInfoIsValid:
            self.phiInfoIsValid = True

    def setPhiGeometry(self, center, ccwHome, cwHome, angle=0, onlyIfClear=True):
        if onlyIfClear and self.phiInfoIsValid:
            return

        self.phiInfo['center'] = center
        self.phiInfo['ccwHome'] = ccwHome
        self.phiInfo['cwHome'] = cwHome
        self.phiInfo['angle'] = angle

        dAng = (cwHome - ccwHome) % (np.pi*2)
        stopped = np.where(dAng < np.deg2rad(180.0))[0]
        if len(stopped) > 0:
            self.logger.error(f"phi ranges for cobras {stopped+1} are too small: "
                              f"CW={np.rad2deg(cwHome[stopped])} "
                              f"CCW={np.rad2deg(ccwHome[stopped])}")
            self.logger.error(f"ranges={np.round(np.rad2deg(dAng[stopped]), 2)}")

        if not self.phiInfoIsValid:
            self.phiInfoIsValid = True

    def setThetaGeometryFromRun(self, geometryRun, angle=0, onlyIfClear=True):
        if onlyIfClear and self.thetaInfoIsValid:
            return
        if isinstance(geometryRun, str):
            geometryRun = pathlib.Path(geometryRun)

        center = np.load(geometryRun / 'data' / 'thetaCenter.npy')
        thetaFW = np.load(geometryRun / 'data' / 'thetaFW.npy')
        thetaRV = np.load(geometryRun / 'data' / 'thetaRV.npy')
        angRV = np.load(geometryRun / 'data' / 'thetaAngRV.npy')

        cwHome = np.zeros(self.nCobras)
        ccwHome = np.zeros(self.nCobras)
        for m in range(self.nCobras):
            maxR = 0
            maxIdx = 0
            for n in range(thetaFW.shape[1]):
                ccwH = np.angle(thetaFW[m,n,0] - center[m])
                cwH = np.angle(thetaRV[m,n,0] - center[m])
                curR = (cwH - ccwH + np.pi) % (np.pi*2) + np.pi
                if curR > maxR:
                    maxR = curR
                    maxIdx = n
            if self.thetaInfoIsValid:
                lastR = (self.thetaInfo['cwHome'][m] - self.thetaInfo['ccwHome'][m] + np.pi) % (np.pi*2) + np.pi
            else:
                lastR = 0
            if curR >= lastR:
                ccwHome[m] = np.angle(thetaFW[m,maxIdx,0] - center[m]) % (np.pi*2)
                cwHome[m] = np.angle(thetaRV[m,maxIdx,0] - center[m]) % (np.pi*2)
            else:
                ccwHome[m] = self.thetaInfo['ccwHome'][m]
                cwHome[m] = self.thetaInfo['cwHome'][m]
                center[m] = self.thetaInfo['center'][m]

        self.thetaInfo['center'] = center
        self.thetaInfo['ccwHome'] = ccwHome
        self.thetaInfo['cwHome'] = cwHome
        self.thetaInfo['angle'] = angle

        dAng = (self.thetaInfo['cwHome'] - self.thetaInfo['ccwHome'] + np.pi) % (np.pi*2) + np.pi
        stopped = np.where(dAng < np.deg2rad(370.0))[0]
        if len(stopped) > 0:
            self.logger.error(f"theta ranges for cobras {stopped+1} are too small: "
                              f"CW={np.rad2deg(self.thetaInfo['cwHome'][stopped])} "
                              f"CCW={np.rad2deg(self.thetaInfo['ccwHome'][stopped])}")
            self.logger.error(f"     {np.round(np.rad2deg(dAng[stopped]), 2)}")

        if not self.thetaInfoIsValid:
            self.thetaInfoIsValid = True

    def setThetaGeometry(self, center, ccwHome, cwHome, angle=0, onlyIfClear=True):
        if onlyIfClear and self.thetaInfoIsValid:
            return

        self.thetaInfo['center'] = center
        self.thetaInfo['ccwHome'] = ccwHome
        self.thetaInfo['cwHome'] = cwHome
        self.thetaInfo['angle'] = angle

        dAng = (cwHome - ccwHome + np.pi) % (np.pi*2) + np.pi
        stopped = np.where(dAng < np.deg2rad(370.0))[0]
        if len(stopped) > 0:
            self.logger.error(f"theta ranges for cobras {stopped+1} are too small: "
                              f"CW={np.rad2deg(cwHome[stopped])} "
                              f"CCW={np.rad2deg(ccwHome[stopped])}")
            self.logger.error(f"range={np.round(np.rad2deg(dAng[stopped]), 2)}")

        if not self.thetaInfoIsValid:
            self.thetaInfoIsValid = True

    def thetaFWDone(self, thetas, k, needAtEnd=3,
                    closeEnough=np.deg2rad(1), limitTolerance=np.deg2rad(5)):
        """ Return a mask of the cobras which we deem at the FW theta limit.

        Args
        ----
        thetas : `np.array` of `complex`
          2 or 3d array of measured positions.
          0th axis is cobra, last axis is iteration
        k : integer
          the iteration we just made.
        needAtEnd : integer
          how many iterations we require to be at the same position
        closeEnough : radians
          how close the last needAtEnd point must be to each other.
        limitTolerance : radians
          how close to the known FW limit the last (kth) point must be.

        Returns
        -------
        doneMask : array of `bool`
          True for the cobras which are at the FW limit.
        endDiffs : array of radians
          The last `needAtEnd` angles to the limit
        """

        if self.thetaInfoIsValid:
            return calculus.mapDone(self.thetaInfo['center'], thetas, self.thetaInfo['cwHome'], k,
                                 needAtEnd=needAtEnd, closeEnough=closeEnough,
                                 limitTolerance=limitTolerance)
        else:
            return None, None

    def thetaRVDone(self, thetas, k, needAtEnd=3,
                    closeEnough=np.deg2rad(1), limitTolerance=np.deg2rad(5)):
        """ Return a mask of the cobras which we deem at the RV theta limit.

        See `thetaFWDone`
        """
        if self.thetaInfoIsValid:
            return calculus.mapDone(self.thetaInfo['center'], thetas, self.thetaInfo['ccwHome'], k,
                                 needAtEnd=needAtEnd, closeEnough=closeEnough,
                                 limitTolerance=limitTolerance)
        else:
            return None, None

    def phiFWDone(self, phis, k, needAtEnd=3, closeEnough=np.deg2rad(1), limitTolerance=np.deg2rad(5)):
        """ Return a mask of the cobras which we deem at the FW phi limit.

        See `thetaFWDone`
        """
        if self.phiInfoIsValid:
            return calculus.mapDone(self.phiInfo['center'], phis, self.phiInfo['cwHome'], k,
                                 needAtEnd=needAtEnd, closeEnough=closeEnough,
                                 limitTolerance=limitTolerance)
        else:
            return None, None

    def phiRVDone(self, phis, k, needAtEnd=3, closeEnough=np.deg2rad(1), limitTolerance=np.deg2rad(5)):
        """ Return a mask of the cobras which we deem at the RV phi limit.

        See `thetaFWDone`
        """
        if self.phiInfoIsValid:
            return calculus.mapDone(self.phiInfo['center'], phis, self.phiInfo['ccwHome'], k,
                                 needAtEnd=needAtEnd, closeEnough=closeEnough,
                                 limitTolerance=limitTolerance)
        else:
            return None, None

    def roundTripForPhi(self, steps=250, totalSteps=5000, repeat=1, fast=False,
                        phiOnTime=None, limitOnTime=0.08, limitSteps=5000):
        
        """ move all phi arms from CCW to CW hard stops and then back, in steps and return the positions """
        if self.trajectoryMode:
            raise RuntimeError('roundTrip command not available in trajectoryMode mode!')
        if self.mode != self.phiMode:
            raise RuntimeError('Switch to phi mode for this operation!')
        self.connect(False)

        # backup current on-times
        defaultOnTimeFast = np.copy([self.calibModel.motorOntimeFwd2,
                                      self.calibModel.motorOntimeRev2])
        defaultOnTimeSlow = np.copy([self.calibModel.motorOntimeSlowFwd2,
                                      self.calibModel.motorOntimeSlowRev2])

        # set fast on-time to a large value so it can cover the whole range, set slow on-time to the desired value.
        fastOnTime = [np.full(self.nCobras, limitOnTime)] * 2
        if phiOnTime is not None:
            if np.isscalar(phiOnTime):
                slowOnTime = [np.full(self.nCobras, phiOnTime)] * 2
            else:
                slowOnTime = phiOnTime
        elif fast:
            slowOnTime = defaultOnTimeFast
        else:
            slowOnTime = defaultOnTimeSlow

        # store steps and on-times
        dataPath = self.runManager.dataDir
        np.save(dataPath / 'steps', steps)
        np.save(dataPath / 'ontime', slowOnTime)

        # update ontimes for test
        self.calibModel.updateOntimes(phiFwd=fastOnTime[0], phiRev=fastOnTime[1], fast=True)
        self.calibModel.updateOntimes(phiFwd=slowOnTime[0], phiRev=slowOnTime[1], fast=False)

        iteration = totalSteps // steps
        phiFW = np.zeros((self.nCobras, repeat, iteration+1), dtype=complex)
        phiRV = np.zeros((self.nCobras, repeat, iteration+1), dtype=complex)

        self.pfi.resetMotorScaling(self.goodCobras, 'phi')
        self.logger.info(f'phi home {-limitSteps} steps')
        self.pfi.moveAllSteps(self.goodCobras, 0, -limitSteps)  # default is fast
        for n in range(repeat):
            if n > 0:
                self.actor.visitor.forceNewVisit()

            self.cam.resetStack(f'phiForwardStack{n}.fits')

            # forward phi motor maps
            phiFW[self.visibleIdx, n, 0] = self.exposeAndExtractPositions(f'phiBegin{n}.fits', 
                dbMatch=True, doStack=False)[self.visibleIdx]

            self.cobraInfo['position'][self.visibleIdx] = phiFW[self.visibleIdx, n, 0]

            notdoneMask = np.zeros(len(phiFW), 'bool')
            notdoneMask[self.goodIdx] = True
            for k in range(iteration):
                self.logger.info(f'{n+1}/{repeat} phi forward to {(k+1)*steps}')
                self.pfi.moveAllSteps(self.allCobras[notdoneMask], 0, steps, phiFast=False)
                # Here we turn-off dbMatch because we need good matching 
                phiFW[self.visibleIdx, n, k+1] = self.exposeAndExtractPositions(f'phiForward{n}N{k}.fits',
                                                    guess=phiFW[:, n, k], tolerance=1.0, dbMatch = True, doStack=False)[self.visibleIdx]

                self.cobraInfo['position'][self.visibleIdx] = phiFW[self.visibleIdx, n, k+1]
                doneMask, lastAngles = self.phiFWDone(phiFW[:,n,:], k)
                if doneMask is not None:
                    newlyDone = doneMask & notdoneMask
                    if np.any(newlyDone):
                        notdoneMask &= ~doneMask
                        self.logger.info(f'done: {np.where(newlyDone)[0]}, {(notdoneMask == True).sum()} left')
                if not np.any(notdoneMask):
                    phiFW[self.visibleIdx, n, k+2:] = phiFW[self.visibleIdx, n, k+1][:,None]
                    break
            if doneMask is not None and np.any(notdoneMask) and self.phiInfoIsValid:
                self.logger.warning(f'{(notdoneMask == True).sum()} cobras did not reach phi CW limit:')
                for c_i in np.where(notdoneMask)[0]:
                    c = self.allCobras[c_i]
                    d = np.rad2deg(lastAngles[c_i])
                    with np.printoptions(precision=2, suppress=True):
                        self.logger.warning(f'  {str(c)}: {d}')

            # make sure it goes to the limit
            self.logger.info(f'{n+1}/{repeat} phi forward {limitSteps} to limit')
            self.pfi.moveAllSteps(self.goodCobras, 0, limitSteps)  # fast to limit

            # calculate phi centers
            centers = np.zeros(self.nCobras, 'complex')
            isValid = np.zeros(self.nCobras, 'bool')
            for c_i in self.goodIdx:
                x, y, r = calculus.circle_fitting(phiFW[c_i,n])
                ratio = r / self.calibModel.L2[c_i]
                if ratio < 1.25 and ratio > 0.8:
                    centers[c_i] = x + y * (1j)
                    isValid[c_i] = True
            for c_i in self.visibleIdx:
                if not isValid[c_i]:
                    modId = c_i // self.nCobrasPerModule
                    brdId = (c_i - modId*self.nCobrasPerModule) % 2
                    neighbors = np.arange(modId*self.nCobrasPerModule+brdId, (modId+1)*self.nCobrasPerModule, 2)
                    validNeighbors = neighbors[isValid[neighbors]]
                    if len(validNeighbors) > 0:
                        offset = np.average(centers[validNeighbors] - self.calibModel.centers[validNeighbors])
                        centers[c_i] = self.calibModel.centers[c_i] + offset
                    else:
                        centers[c_i] = np.average(phiFW[c_i, n])

            self.actor.visitor.forceNewVisit()

            # reverse phi motor maps
            self.cam.resetStack(f'phiReverseStack{n}.fits')
            phiRV[self.visibleIdx, n, 0] = self.exposeAndExtractPositions(f'phiEnd{n}.fits', tolerance=1.0,
                                                        guess=centers, dbMatch=True, doStack=False)[self.visibleIdx]
            self.cobraInfo['position'][self.visibleIdx] = phiRV[self.visibleIdx, n, 0]

            notdoneMask = np.zeros(len(phiRV), 'bool')
            notdoneMask[self.goodIdx] = True
            for k in range(iteration):
                self.logger.info(f'{n+1}/{repeat} phi backward to {(k+1)*steps}')
                self.pfi.moveAllSteps(self.allCobras[notdoneMask], 0, -steps, phiFast=False)
                # Use the last position for guess.
                phiRV[self.visibleIdx, n, k+1] = self.exposeAndExtractPositions(f'phiReverse{n}N{k}.fits',
                                                            guess=phiRV[:, n, k],
                                                            tolerance=1.0, dbMatch=True, doStack=False)[self.visibleIdx]
                self.cobraInfo['position'][self.visibleIdx] = phiRV[self.visibleIdx, n, k+1]
                doneMask, lastAngles = self.phiRVDone(phiRV[:,n,:], k)
                if doneMask is not None:
                    newlyDone = doneMask & notdoneMask
                    if np.any(newlyDone):
                        notdoneMask &= ~doneMask
                        self.logger.info(f'done: {np.where(newlyDone)[0]}, {(notdoneMask == True).sum()} left')
                if not np.any(notdoneMask):
                    phiRV[self.visibleIdx, n, k+2:] = phiRV[self.visibleIdx, n, k+1][:,None]
                    break

            if doneMask is not None and np.any(notdoneMask) and self.phiInfoIsValid:
                self.logger.warning(f'{(notdoneMask == True).sum()} did not reach phi CCW limit:')
                for c_i in np.where(notdoneMask)[0]:
                    c = self.allCobras[c_i]
                    d = np.rad2deg(lastAngles[c_i])
                    with np.printoptions(precision=2, suppress=True):
                        self.logger.warning(f'  {str(c)}: {d}')

            # At the end, make sure the cobra back to the hard stop
            self.logger.info(f'{n+1}/{repeat} phi reverse {-limitSteps} steps to limit')
            self.pfi.moveAllSteps(self.goodCobras, 0, -limitSteps)  # fast to limit

        # restore ontimes after test
        self.calibModel.updateOntimes(phiFwd=defaultOnTimeFast[0], phiRev=defaultOnTimeFast[1], fast=True)
        self.calibModel.updateOntimes(phiFwd=defaultOnTimeSlow[0], phiRev=defaultOnTimeSlow[1], fast=False)

        # save calculation result
        np.save(dataPath / 'phiFW', phiFW)
        np.save(dataPath / 'phiRV', phiRV)

        self.setCurrentAngles(self.goodCobras, phiAngles=0)
        return dataPath, phiFW, phiRV

    def roundTripForTheta(self, steps=500, totalSteps=10000, repeat=1, fast=False, thetaOnTime=None,
                        limitOnTime=0.08, limitSteps=10000, force=False):
        
        """ 
            move all theta arms from CCW to CW hard stops and then back, in steps and return the positions 
            steps: number of steps to move in each iteration
            totalSteps: total number of steps to move from CCW to CW hard stop
            repeat: number of times to repeat the round trip
            fast: if True, use fast on-time for the whole round trip, otherwise use slow on-time for the whole round trip
            thetaOnTime: if not None, use this on-time for the whole round trip, otherwise use the default on-time for the whole round trip
            limitOnTime: on-time to use for the final move to the hard stop
            limitSteps: number of steps to move to the hard stop
            force: if True, ignore the thetaInfoIsValid flag and force the round trip, otherwise, if thetaInfoIsValid is True, 
                    and some cobras did not reach the hard stop, raise a warning and return the data, otherwise, if thetaInfoIsValid is False, raise a warning and return the data
        """
        if self.trajectoryMode:
            raise RuntimeError('roundTrip command not available in trajectoryMode mode!')
        if self.mode != self.thetaMode:
            raise RuntimeError('Switch to theta mode for this operation!')
        self.connect(False)

        # backup current on-times
        defaultOnTimeFast = np.copy([self.calibModel.motorOntimeFwd1,
                                      self.calibModel.motorOntimeRev1])
        defaultOnTimeSlow = np.copy([self.calibModel.motorOntimeSlowFwd1,
                                      self.calibModel.motorOntimeSlowRev1])

        # set fast on-time to a large value so it can cover the whole range, set slow on-time to the desired value.
        fastOnTime = [np.full(self.nCobras, limitOnTime)] * 2
        if thetaOnTime is not None:
            if np.isscalar(thetaOnTime):
                slowOnTime = [np.full(self.nCobras, thetaOnTime)] * 2
            else:
                slowOnTime = thetaOnTime
        elif fast:
            slowOnTime = defaultOnTimeFast
        else:
            slowOnTime = defaultOnTimeSlow

        # store steps and on-times
        dataPath = self.runManager.dataDir
        np.save(dataPath / 'steps', steps)
        np.save(dataPath / 'ontime', slowOnTime)

        # update ontimes for test
        self.calibModel.updateOntimes(thetaFwd=fastOnTime[0], thetaRev=fastOnTime[1], fast=True)
        self.calibModel.updateOntimes(thetaFwd=slowOnTime[0], thetaRev=slowOnTime[1], fast=False)

        iteration = totalSteps // steps
        thetaFW = np.zeros((self.nCobras, repeat, iteration+1), dtype=complex)
        thetaRV = np.zeros((self.nCobras, repeat, iteration+1), dtype=complex)

        self.pfi.resetMotorScaling(self.goodCobras, 'theta')
        self.logger.info(f'theta home {-limitSteps} steps')
        self.pfi.moveAllSteps(self.goodCobras, -limitSteps, 0)  # default is fast
        for n in range(repeat):
            if n > 0:
                self.actor.visitor.forceNewVisit()

            self.cam.resetStack(f'thetaForwardStack{n}.fits')

            # forward theta motor maps
            thetaFW[self.visibleIdx, n, 0] = self.exposeAndExtractPositions(f'thetaBegin{n}.fits',
                                                                        dbMatch=True, doStack=False)[self.visibleIdx]

            self.cobraInfo['position'][self.visibleIdx] = thetaFW[self.visibleIdx, n, 0]

            notdoneMask = np.zeros(self.nCobras, 'bool')
            notdoneMask[self.goodIdx] = True
            for k in range(iteration):
                self.logger.info(f'{n+1}/{repeat} theta forward to {(k+1)*steps}/{totalSteps}')
                self.pfi.moveAllSteps(self.allCobras[notdoneMask], steps, 0, thetaFast=False)
                #thetaFW[self.visibleIdx, n, k+1] = self.exposeAndExtractPositions(f'thetaForward{n}N{k}.fits',
                #                                        arm='theta',guess=thetaFW[self.visibleIdx, n, k],tolerance=0.02)
                thetaFW[self.visibleIdx, n, k+1] = self.exposeAndExtractPositions(f'thetaForward{n}N{k}.fits'
                                                                                  ,dbMatch=True, doStack=False)[self.visibleIdx]


                self.cobraInfo['position'][self.visibleIdx] = thetaFW[self.visibleIdx, n, k+1]

                doneMask, lastAngles = self.thetaFWDone(thetaFW[:,n,:], k)
                if doneMask is not None and not force:
                    newlyDone = doneMask & notdoneMask
                    if np.any(newlyDone):
                        notdoneMask &= ~doneMask
                        self.logger.info(f'done: {np.where(newlyDone)[0]}, {(notdoneMask == True).sum()} left')
                if not np.any(notdoneMask):
                    thetaFW[self.visibleIdx, n, k+2:] = thetaFW[self.visibleIdx, n, k+1][:,None]
                    break
            if doneMask is not None and np.any(notdoneMask) and self.thetaInfoIsValid and not force:
                self.logger.warning(f'{(notdoneMask == True).sum()} cobras did not reach theta CW limit:')
                for c_i in np.where(notdoneMask)[0]:
                    c = self.allCobras[c_i]
                    d = np.rad2deg(lastAngles[c_i])
                    with np.printoptions(precision=2, suppress=True):
                        self.logger.warning(f'  {str(c)}: {d}')

            # make sure it goes to the limit
            self.logger.info(f'{n+1}/{repeat} theta forward {limitSteps} to limit')
            self.pfi.moveAllSteps(self.goodCobras, limitSteps, 0)  # fast to limit

            self.actor.visitor.forceNewVisit()

            # reverse theta motor maps
            self.cam.resetStack(f'thetaReverseStack{n}.fits')
            #thetaRV[self.visibleIdx, n, 0] = self.exposeAndExtractPositions(f'thetaEnd{n}.fits',arm='theta',
            #                                        guess=thetaFW[self.visibleIdx, n, -1],tolerance=0.02)
            thetaRV[self.visibleIdx, n, 0] = self.exposeAndExtractPositions(f'thetaEnd{n}.fits',dbMatch=True, doStack=False)[self.visibleIdx]


            self.cobraInfo['position'][self.visibleIdx] = thetaRV[self.visibleIdx, n, 0]

            notdoneMask = np.zeros(self.nCobras, 'bool')
            notdoneMask[self.goodIdx] = True
            for k in range(iteration):
                self.logger.info(f'{n+1}/{repeat} theta backward to {(k+1)*steps}/{totalSteps}')
                self.pfi.moveAllSteps(self.allCobras[notdoneMask], -steps, 0, thetaFast=False)
                #thetaRV[self.visibleIdx, n, k+1] = self.exposeAndExtractPositions(f'thetaReverse{n}N{k}.fits',
                #                                    arm='theta',guess=thetaRV[self.visibleIdx, n, k],tolerance=0.02)
                thetaRV[self.visibleIdx, n, k+1] = self.exposeAndExtractPositions(f'thetaReverse{n}N{k}.fits',dbMatch=True, doStack=False)[self.visibleIdx]


                self.cobraInfo['position'][self.visibleIdx] = thetaRV[self.visibleIdx, n, k+1]
                doneMask, lastAngles = self.thetaRVDone(thetaRV[:,n,:], k)
                if doneMask is not None and not force:
                    newlyDone = doneMask & notdoneMask
                    if np.any(newlyDone):
                        notdoneMask &= ~doneMask
                        self.logger.info(f'done: {np.where(newlyDone)[0]}, {(notdoneMask == True).sum()} left')
                if not np.any(notdoneMask):
                    thetaRV[self.visibleIdx, n, k+2:] = thetaRV[self.visibleIdx, n, k+1][:,None]
                    break

            if doneMask is not None and np.any(notdoneMask) and self.thetaInfoIsValid and not force:
                self.logger.warning(f'{(notdoneMask == True).sum()} did not reach theta CCW limit:')
                for c_i in np.where(notdoneMask)[0]:
                    c = self.allCobras[c_i]
                    d = np.rad2deg(lastAngles[c_i])
                    with np.printoptions(precision=2, suppress=True):
                        self.logger.warning(f'  {str(c)}: {d}')

            # At the end, make sure the cobra back to the hard stop
            self.logger.info(f'{n+1}/{repeat} theta reverse {-limitSteps} steps to limit')
            self.pfi.moveAllSteps(self.goodCobras, -limitSteps, 0)  # fast to limit

        # restore ontimes after test
        self.calibModel.updateOntimes(thetaFwd=defaultOnTimeFast[0], thetaRev=defaultOnTimeFast[1], fast=True)
        self.calibModel.updateOntimes(thetaFwd=defaultOnTimeSlow[0], thetaRev=defaultOnTimeSlow[1], fast=False)

        # save calculation result
        np.save(dataPath / 'thetaFW', thetaFW)
        np.save(dataPath / 'thetaRV', thetaRV)

        self.setCurrentAngles(self.goodCobras, thetaAngles=0)
        return dataPath, thetaFW, thetaRV

    def camResetStack(self, doStack=False):
        if not self.trajectoryMode and self.cam is not None:
            self.cam.resetStack(doStack)
