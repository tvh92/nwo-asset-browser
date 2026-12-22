"""The names of the clips of Secret Agent Clank on PS2.

The PS2 disc has every clip's number but blanked names. These are the PSP game's: each list has as many clips as the PS2 library, with
the same lengths clip for clip. The files cut a name at 8 characters."""
from __future__ import annotations

LISTS = {
    'AgentsOfDoom': 'AOD_IDLE AOD_WALK AOD_RUN AOD_SPRI AOD_BITE AOD_JUMP AOD_FALL AOD_LAND AOD_FLY AOD_FIRE',
    'AmoeboidM': 'IDLE RUN BITE JUMPFALL JUMPLAND DAMMINOR DEATH DAMMAJOR GARGLE SPEW ROAR',
    'AmoeboidS': 'IDLE RUN BITE JUMPFALL JUMPLAND DAMMINOR DEATH FLY',
    'ArabRussian': 'IDLE CONSIDER BUTTON EXPLAINI DAMAGE_T DAMAGE_B DAMAGE_F GUN_AIM GUN_FIRE GUN_RETU DUCK LEAN_IN AGITATED',
    'BPDanceMan_BACK': 'IDLE IDLE2 REACT',
    'BPDanceWoman_BACK': 'Idle1 Idle2 React',
    'BPHawker_BACK': 'IDLE1 IDLE2 REACT REACT',
    'BPLoungeMan_BACK': 'IDLE1 IDLE2 REACT',
    'BPWindowWoman_BACK': 'IDLE IDLEEXTR',
    'BallroomBotM': 'Attack ChefIdle NormIdle NormClap Play',
    'BallroomBotW': 'IDLE1 IDLE2 CLAP',
    'BeeMineGlove': 'IDLE EXPAND CONTRACT RUNTOSS STANDTOS',
    'BigDaddy': 'IDLE ATK ATK_IDLE DEATH BIG_HIT SMALLHIT IDLE2 IDLELOOK RUN TDREACT TD_PUSH WALK NOTICE MELEE',
    'BirdMask FruitHat Newspaper': 'PICKUP IDLE RETURN',
    'BlowTorchCase': 'Idle Expand Shoot ShootEnd',
    'BoltBoss': 'INTRO TURN JUMP PUNCH THUNDER JUNK DEATH IDLE',
    'BoltThief GooSlinger': (
        'Idle SuckFace Laugh Walk HoovPrep HoovCycl HoovToId AlertSea AlertRun AlertSho BattBack BattForw BattLeft BattRite FireBack '
        'FireForw FireLeft FireRite BoltBomb HitMinor HitMinr2 HitMajSt HitMajCy HitMajLd DeathHit STHTKD Dizzy'),
    'CactusPirate FungalPirate': (
        'IDLE ALERT DEATH GETHIT KNOKBACK PUSHBTTN RUN FIRE SPWNFLIP SPAWN SPWNSPIN MELEE HITSPACE JMPSTART JMPCYCLE JMPLAND'),
    'CasinoBotM CasinoBotW': 'IDLE WALK SLOT_PUL SLOT_LOS SLOT_WIN CARDS SURPRISE HYSTERIC',
    'CasinoGuard': 'idle walk',
    'CasinoNightGuard Watchman': (
        'IDLE MELEE DMG_BIG DMG_SMAL DEATH FIRE_GUN IDLE2 ALARM RUN SEARCH PUSH TKD1REAR WALK NOTICE WALK2 COM_INTR COM_LOOP COM_VARY '
        'COM_OUTR BUTTON_P IDLE_ALT POINT_GU IDLE_GUN DIZZY'),
    'Clank ClankCowboy Klunk': (
        'IDLE_DEF WALK RUN JUMP FALL_CYC LANDING PUNCH PUNCH2 PUNCH3 GET_HIT DEATH GLIDE TieThrow TieWait TieCatch TieReady STDSmal1 '
        'STDLrge1 STDGnrl1 LdgEngag LdgIdle LdgMoveL LdgMoveR LdgPush DblJump CuffStar CuffIdle CuffFire B1LaserF B1LaserS B1Intro B1Dash2 '
        'Backward JumpR JumpRFal JumpRDbl JumpRLnd JumpL JumpLFal JumpLDbl JumpLLnd JumpB JumpBFal JumpBDbl JumpBLnd NewsPick NewsIdle '
        'NewsRtrn MaskPick MaskIdle MaskRtrn FrutPick FrutIdle FrutRtrn Bondage FrontFli CrabWalk CrabJump ToCrab WallHide GuardHit NoGuard '
        'CeilHide CeilSlid DropKO DropFail DshSld3m BushDive BushMove BushExit BushHit LaserWin LaserBad BrkDance HeelClic ClicFail '
        'PenStart PenIdle PenFireS DnceStrt Dance1aI Dance1aF Dance1aS Dance1bI Dance1bF Dance1bS Dance1cF Dance1cS Dance1dF Dance1dS '
        'Dance2aF Dance2aS Dance2bF Dance2bS Dance2cF Dance2cS Dance2dF Dance2dS Dance3aF Dance3bS Dance3bF Dance2cS Dance3cF Dance3dS '
        'Dance3dF Dance2aS VineStrt VineIdle VineFire PushButt KickStrt KickFall KickFlip Casino01 Casino02 Casino03 Casino04 Casino05 '
        'Casino06 Casino07 Casino08 KlnkPack KlnkShdw KTDGive1 KTDTake1 WADE ClipPOut ClipIdle ClipThro KnukPOut KnukIdle KunkPunR KunkPunL '
        'HoloShld HoloSIdl HoloPOut HoloIdle FlDamJmp FlDamFly PenFire CaseStrt CaseIdle CaseFire GlasStrt GlassUse HidePedS HidePedE '
        'HidePipS HidePipE HideLefS HideLefE HideLmpS HideLmpE BoltPick GenPick SHIP_IN SHIP_OUT SHIP_IN_ OMNI_STR OMNI_END IdleExtr '
        'MssnFail HoloDisg SmkeBomb Drown HidePdS2 HidePdE2 CaseFStr CaseFEnd HidePdS3 HidePdE3'),
    'ClankPack': 'CLANK_ID CLANK_GL CLANK_ID CLANK_ID CLANK_YA',
    'CorpseBlossom': 'Grow Idle Death',
    'Countess': (
        'BEGIN 01AINTRO 01AFAIL 01AWIN 01BINTRO 01BFAIL 01BWIN 01CFAIL 01CWIN 01DFAIL 01DWIN 02AFAIL 02AWIN 02BFAIL 02BWIN 02CFAIL 02CWIN '
        '02DFAIL 02DWIN 03AFAIL 03AWIN 03BFAIL 03BWIN 03CFAIL 03CWIN 03DFAIL 03DWIN TEMP'),
    'Drone': 'IDLE IDLE2 HIT DEATH_1 DEATH_2 DEATH_3 IDLE_GUN TO_ATK SHOOT RUN RUN_GUN WALK DIZZY',
    'DualBlasterHUD PirateCannon holoknuckles': 'NULL',
    'EnemyCar': 'CarIdle CloseHoo OpenHood LeftRamC LeftRamO RightRam RightRam Wipeout',
    'EnemyCycle': 'ANIM_IDL FRONT_OP FRONT_CL LEFT_OPE LEFT_CLO RIGHT_OP RIGHT_CL WIPEOUT',
    'EnemyEliteCar': 'CarIdle OpenHood CloseHoo LeftRamC LeftRamO RightRam RightRam OpenMiss CloseMis OpenOil CloseOil Wipeout',
    'EnemyJetski': 'ANIM_IDL LASER_OP LASER_CL LEFT_OPE LEFT_CLO RIGHT_OP RIGHT_CL WIPEOUT',
    'EnemySpeedBoat': (
        'BoatIdle LaserOut LaserIn FoilsOut FoilsIn PistonOu PistonIn PistonOu PistonIn RearOut RearIn TorpedoO TorpedoI TorpedoO TorpedoI '
        'FrontTor'),
    'EnemyVan': 'ANIM_IDL MINE_OPE MINE_CLO BACK_OPE BACK_CLO',
    'ExpatConstruct': (
        'IDLE IDLE2 POINT WALK_F WALK_B RUN STRAFE_L STRAFE_R JMP_STRT JMP_LOOP JMP_END GUN_STAR GUN_FIRE GUN_END EXP_STRT EXP_FIRE MELEE '
        'SURPRISE STAND_SE WALK_SEA DAM_MIN DAM_MAJ DEATH STD1 PUSH HANG DIZZY'),
    'ExpatDiver ExpatSpyBots': (
        'IDLE IDLE2 POINT WALK_F WALK_B RUN STRAFE_L STRAFE_R JMP_STRT JMP_LOOP JMP_END GUN_STRT GUN_FIRE GUN_END EXP_STRT EXP_FIRE MELEE '
        'SURPRISE STAND_SE WALK_SEA DAM_MIN DAM_MAJ DEATH STD1 PUSH HANG DIZZY'),
    'FatTenacle': 'Idle GetHit Release ReleaseP',
    'GadgetBotLever OperaLever': 'IDLE PULL HOLD RELEASE',
    'GadgetBotSwing': 'SWING',
    'GiantClank': 'SUPER_DE SUPER_HI SUPER_ID SUPER_SH',
    'GiantQwark Qwark QwarkCowboy': (
        'BlockBgn BlockCyc BlsrIdle BlsrPOut BlsrShot Death DodgeBak DodgeFor DodgeLef DodgeRig GetHit HoverBak HoverFor HoverLft HoverRgt '
        'Idle IdleExtr IdleExtr KBFly KBHit KBRecove Punch1 Punch2 Punch3 MegaPull MegaShot HvrLRtrn HvrRRtrn Dizzy SpinAtk Mower DizyIdle'),
    'Gladiator GladiatorShower': (
        'DASH_INT DASH_LOO DASH_OUT DEATH_IN DEATH_LO DEATH_Ou FALL FLINCH HITMAJOR HITMAJOR HITMAJOR HITMINOR IDLE JUMP_SLA JUMP_SLA '
        'JUMP_SLA LAND RUN CHECK CHARGEAT SLAMCYCL SLAM SLAMPREP L_STEP R_Step ATK TAUNT WALK'),
    'HellaCopter': 'IDLE BANKRGHT BANKLEFT',
    'HenchBot HenchBotPlain': (
        'Idle Walk SmallHop LargeHop LargeHop JumpStar JumpCycl JumpLand AttkBite AttkRam ChargePr ChargeRu ChargeHe ChargeSk Engergiz '
        'GetHit GetHitBi Knockbac Knockbac Knockbac Death DeathHit DeathFal DeathLan Twitch Explode SmHopLoo LgHopLoo Dizzy'),
    'Jack': (
        'IDLE WALK RUN STRAFE_L STRAFE_R RUN_BACK TAUNT HIT_MIN DEATH HAT_GRAB HAT_THRW HAT_IDLE CARD_STR CARD_FIR CARD_IDL CARD_END '
        'ROC_STRT ROC_FIRE ROC_RTRN SuperRoc RunCann IdleCann HAT_GCan HAT_TCan HAT_ICan'),
    'JackHat': 'EXPAND',
    'Kingpin': (
        'IDLE LOOK_ARO WALK RUN JUMP_TAK JUMP_FAL JUMP_LAN SURPRISE SUSPICIO ALERT_ID POINT RunSmall RunBack FireWall IdleBoss Repair '
        'StartRep EndRep Windfire Windfire Windfire SKID'),
    'KlunkRatchet': 'Idle Run StrfeBck Repair StartRep Jump Idle2Hnd',
    'KudzuEye': 'CLOSE CLOSEIDL OPEN OPENIDLE',
    'KudzuTentacle': 'IDLE1 IDLE2 Slap',
    'LawnMower': 'Idle TakeOff Drive RunOver',
    'LizardThug LizardThugShower SeaLemur': (
        'IDLE FISTPUMP TAUNT RUN JUMPPREP JUMPFALL JUMPLAND SHIVVIN GUNSTART GUNFIRE GUNEND COCKTAIL HITMINOR HITMAJOR DEATHHIT DEATHFAL '
        'DEATHLAN LEMURRUN POOTHROW'),
    'LunaBoss': 'PlaneIdl',
    'MadCow': 'CHARGE',
    'MayBeKitten': 'CLOSE OPEN',
    'MegaRock throwtie': 'null',
    'MicroBot': (
        'ATTACK DEATH FLY IDLE1 IDLE2 JOG2ms RUN3ms DETPREP ELECTRO FALLIDLE JUMPBITE LAND LETGO SWINGIDL TRAPBITE BRIDGECR GETHIT RECHARGE '
        'PERKUP JOGBACKU STACKIDL SWINGGAP LEVRGRAB LEVRHOLD LEVRSTOP PUTONHED NUDGE SHOCKED RUNBACKU REPAIRED ROPEDOWN ROPEDROP ROPEUP '
        'Lean CELEBRAT'),
    'Nefarious': 'Idle SweepLsr ThrowBmb Repair StartRep',
    'Ninja': 'APPEAR ATK ATK_WAIT BACKFLIP DEATH GET_HIT IDLE IDLE_SCA HIDE ROOF_JMP ROOF_HOP RUN STOP WALK DIZZY STD KB GROW',
    'OmniKey': 'null put_in put_out',
    'OperaButterfly securitydog': (
        'ATK DEATH HIT GROWL HOWL IDLE INTRO INT_CRAW LEAP_OFF LEAP_FAL LEAP_LND LUNGE_IN LUNGE_LO LUNGE_LN RUN SKID L_TURN L_HOP R_TURN '
        'R_HOP WALK DIZZY'),
    'PlasmaWhip': 'GndStart GndHit1 GndHit2 AirStart AirCycle AirEnd',
    'PottedLeafL PottedLeafR': 'start end',
    'Pygmy': 'IDLE ATTACK DEATHLAU DEATH_FL DEATHLAN GET_HIT WALK',
    'RatchetJail RatchetShower': (
        'IDLE_HAN WALK1 WALK2 RUN JUMP_TAK FALL_CYC JUMP_LAN DOUBLE_J ROCKET_J ROCKET_L JUMP_ATT GLIDE COMBO_1o COMBO_2o COMBO_3o CROUCH '
        'CROUCH_R CROUCH_L GET_HIT AIR_GET_ IDLE_SKY SCREW_EN SCREW_RU SCREW_ID SCREW_WA FIRE_BLA FBOD_BLA LG LG_IDLE LG_PUSH_ LG_MV_RI '
        'LG_MV_LE ZIP_GRAB ZIP_SLID WATER_SL WATER_WA SWIM_TRE SWIM_JUM SWIM BT BT_RUN MAGNA_WA HB_NOSEG HB_TAILG HB_GRABB HB_MUTE HB_METHO '
        'HB_FALL HB_HITWA GRB_INTR GRB_CYCL GRB_LAND GRB_SP GRB_SP_C GRB_SP_L WRENCH_T WALL_KIC GRPL_FIR GRPL_PUL GRPL_CYC FIX_PANE '
        'ELECTRIC DEATH LIQUID_D STRAFE_B JUMP_STR GL GL_LN_LE GL_LN_RI GL_JUMP GL_ATK GL_ATK_2 F2H FIRE_RUN IDLE2 IDLE3 FLAMETHR SKYDIVE '
        'FIRE_POI IDLE_BRE REWARD_A REWARD_B FlatStrt FlatCycl FlatEnd SprtSmDn SprtLgDn SprtSmUp SprtLgUp FIRE_AKI FBOD_AKI IDLE_AKI '
        'FIRE_HEA F2H_RELO SHRINK ENGLARGE GIANT_CL SHIP_IN SHIP_OUT SHIP_IN_ WALLOP_P WALLOP_P WALLOP_P WALLOP_S WALLOP_S WALLOP_S '
        'WhpStart WhpSwng1 WhpSwng2 WhpSlamB WhpSlamC WhpSlamE'),
    'Reeper': (
        'IDLE ROAR TAUNT RUN JUMPTOFF JUMPFALL JUMPLAND SWIPE SPIKSTRT SPIKCYCL SPIKEND VOMTSTRT VOMTCYCL VOMTEND HITMINOR MAJORTO MAJORKB '
        'MAJORRV DETHTOFF DETHCYCL DETHLAND'),
    'RoboTouristW_BACK': 'Idle Looking Hit Fiddle Snap Consider',
    'SexyBot': 'IDLE CASUAL CONSIDER BUTTON_S BUTTON_C BUTTON_E DAMAGE_T DAMAGE_B GUN_STAR GUN_CYCL GUN_FIRE',
    'ShardGun': 'idle expand contract shoot',
    'SharkagatorDeep Sharkaplatform': 'UNDERWAT UNDERWAT KNOCKED_',
    'SpiderBot SpiderBotDiver': (
        'IDLE CELEBRAT FRUSTRAT RUN JUMPSTRT JUMPFALL JUMPLAND ATKBLADE RUNATK CNNCHRG CNNREADY CNNSHOOT CNNSHBIG CNNEND HITMINOR HITMAJOR '
        'HITMSTAR HITMAIR HITMLAND DEATH RUNEND DIZZY'),
    'SpongeDino SpongeMammoth': 'MOVE STOMP',
    'SporeEX': 'Idle Explode',
    'SporeIM': 'Idle Idle2 Idle3 Idle4 Explode ReGrow',
    'StaticMidge': (
        'IDLE IDLE_PER WALK STATIC_S STATIC_L STATIC_E RUN STOMP WHISTLE ALERT_SE DAMAGE_S DAMAGE_F DAMAGE_L CELEBRAT HACK DEATH1 DEATH2 '
        'STD DEATH2_N DIZZY'),
    'Tankman': 'IDLE ATK ATK_IDLE DEATH BIG_HIT SMALLHIT IDLE2 IDLELOOK RUN TDREACT TD_PUSH WALK NOTICE MELEE DIZZY',
    'ThunderUmbrella': 'Appear Contract fold idle IdleUnfo unfold',
    'TitaniumBolt': 'Idle PickUp',
    'Torpedo': 'Idle',
    'Towel': 'TowelDro',
    'Tyranoid TyranoidShower': (
        'IDLE JEER FLINCH RUN ROLLSTRT ROLLCYCL ROLLEND JUMPSTRT JUMPFALL JUMPLAND BITE HOPBACK HITMINOR DETHSTRT DETHCYCL DETHLAND'),
    'Waitress': 'FETCHDRI FETCHDRI FETCHDRI IDLE IDLE_ALT JUMP_INT JUMP_LOO JUMP_OUT RUN HYSTERIC SPOT_CLA SET_DRIN WALK',
    'Walloper': 'idle expand contract',
    'WrenchDefault': 'ANIM_IDL ANIM_EXP ANIM_1OF ANIM_OPE',
    'YetiCube': 'CubeToss',
    'centerblossom': 'Throw Expand Idle Wilt',
    'chuunin': 'APPEAR ATK_STRT ATK_FIRE ATK_LOOP DETHSTRT DETHFALL DETHLAND GET_HIT IDLE LOOK HIDE WALK RUN ENTER DIZZY',
    'clankship': (
        'Still Idle ShipIn ShipOut PushL PushR GetHit WipeOut Death WheelStL WheelcyL WheelEnL WheelStR WheelCyR WheelEnR RollLeft RollRght '
        'FlyBy001 FlyBy002 FlyBy003 FlyBy005 FlyBy006 FlyBy007 Landing0 Landing0 Landing0'),
    'clanksnowboard': (
        'Forward Backward Left Right Center JumpStar JumpFall JumpLand ChckLeft ChckRght GetHit WipeOut SlowStrt SlowCycl SlowEnd Death '
        'DropBomb'),
    'cufflinkbomb': 'LandExpa WalkExpa Walk Hat',
    'doppelgangers': (
        'D_IDLE D_BREAK D_WALK D_MINOR D_TRANSF R_IDLE R_RUN R_SWIPE R_FIRSTR R_FIRCYC R_FIREND R_BOMB R_MINOR R_MAJORS R_MAJORF R_MAJORL '
        'R_TRANSF D_TKDWN R_TKDWN R_DIZZY'),
    'enemyPigs': 'Idle Bite Run Walk WalkFast Idle2 Nuzzle Roll',
    'enemyWarPigs': 'Idle Attack Run Walk WalkFast',
    'flytrap': 'Grab Hold Hold2 BreakFre Swallow',
    'gateGuard': (
        'Ski Trip TreeSmac HitLeft HitRight AimF ChargeF FireF AimL ChargeL FireL AimR ChargeR FireR Jump Fall Land WallHitF WallHitL '
        'WallHitR'),
    'holomonocle': 'IDLE EXPAND',
    'numberWoo': 'IDLE',
    'securityturret': 'ALERT FIRE IDLE',
    'snowdropship': 'Idle BmbDorO BmbDorC',
    'vine': 'ShootOut Idle Die',
    'yeti': 'LiftToss',
    'zillabot': (
        'GET_BLDG THROBLDG CHRGSTRT CHRGCYCL CHRG_END CHER_FLY CHEER FLY_CYCL FLY_HIT GET_HIT INTRO KB_CYCLE KB_START KB_END KNOKBACK LAND '
        'MB_BEGIN MB_CHRG MB_START MB_CYCLE MB_END MSL_STRT MSL_CYCL MSL_END TAILSTRT TAILCYCL TAILSMSH TAILEND TAKE_OFF PUSH DEATH '
        'FLY_ROAR'),
}


def clip_names(library):
    """The clip names of a library, by number; empty where none are known. ``library``: its name, in any case."""
    found = next((names for models, names in LISTS.items() if library.casefold() in models.casefold().split()), '')
    return ['' if name == '-' else name.replace('~', ' ') for name in found.split()]
