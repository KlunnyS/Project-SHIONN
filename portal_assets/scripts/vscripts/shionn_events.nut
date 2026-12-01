SHIONNEpisodeActive <- false;
SHIONNEpisodeFinished <- false;
SHIONNTimeoutDisabled <- false;

function SHIONNEmitEvent(eventName, value)
{
    printl("EVT|" + eventName + "|" + value);
}

function SignalChamberReady()
{
    if (SHIONNEpisodeActive)
    {
        return;
    }

    SHIONNEpisodeActive = true;
    SHIONNEpisodeFinished = false;
    SHIONNEmitEvent("chamber_ready", Time());
}

function SignalGoalReached()
{
    if (!SHIONNEpisodeActive || SHIONNEpisodeFinished)
    {
        return;
    }

    SHIONNEpisodeActive = false;
    SHIONNEpisodeFinished = true;
    SHIONNEmitEvent("goal_reached", 1);
}

function SignalPuzzleProgress(milestone)
{
    if (SHIONNEpisodeActive && !SHIONNEpisodeFinished)
    {
        SHIONNEmitEvent("puzzle_progress", milestone);
    }
}

function SignalCubePickedUp() { SignalPuzzleProgress("cube_picked_up"); }
function SignalButtonActivated() { SignalPuzzleProgress("button_activated"); }
function SignalButtonReleased() { SignalPuzzleProgress("button_released"); }

function SignalEpisodeFailed(reason)
{
    if (!SHIONNEpisodeActive || SHIONNEpisodeFinished)
    {
        return;
    }

    SHIONNEpisodeActive = false;
    SHIONNEpisodeFinished = true;
    SHIONNEmitEvent("episode_failed", reason);
}

function SignalTimeout()
{
    if (SHIONNTimeoutDisabled)
    {
        return;
    }
    SignalEpisodeFailed("timeout");
}

function DisableTimeout()
{
    // The runner arms this before the player enters the chamber start trigger.
    if (SHIONNEpisodeFinished)
    {
        SHIONNEmitEvent("timeout_disable_failed", 1);
        return;
    }
    SHIONNTimeoutDisabled = true;
    SHIONNEmitEvent("timeout_disabled", 1);
}

function DisableTimeoutForRecovery()
{
    // A correction must begin in an active, unfinished chamber.
    if (!SHIONNEpisodeActive || SHIONNEpisodeFinished)
    {
        SHIONNEmitEvent("timeout_disable_failed", 1);
        return;
    }
    DisableTimeout();
}

function SignalOutOfBounds()
{
    SignalEpisodeFailed("out_of_bounds");
}

function SignalPlayerDeath()
{
    SignalEpisodeFailed("player_death");
}

function ResetEpisodeSignals()
{
    SHIONNEpisodeActive = false;
    SHIONNEpisodeFinished = false;
    SHIONNTimeoutDisabled = false;
}
