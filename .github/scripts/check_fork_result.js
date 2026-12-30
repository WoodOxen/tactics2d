// Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
// SPDX-License-Identifier: GPL-3.0-or-later

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

module.exports = async ({ github, context, core }) => {
  const { pull_request: pr, sender } = context.payload;
  const { actions } = github.rest;
  // Match the exact label event encoded by test_fork.yml, including the reviewed commit.
  const title = `Fork #${pr.number} ${pr.head.sha} ${pr.updated_at} safe to test`;
  let run;
  for (let attempt = 0; attempt < 12 && !run; attempt++) {
    const { data } = await actions.listWorkflowRuns({
      ...context.repo,
      workflow_id: 'test_fork.yml',
      event: 'pull_request_target',
      actor: sender.login,
      per_page: 100,
    });
    run = data.workflow_runs.find(item => item.display_title === title);
    if (!run) await sleep(10000);
  }
  if (!run) {
    return core.setFailed('No matching fork run. Check the pull_request_target policy.');
  }

  core.info(`Isolated tests: ${run.html_url}`);
  const request = { ...context.repo, run_id: run.id };
  while (run.status !== 'completed') {
    await sleep(30000);
    run = (await actions.getWorkflowRun(request)).data;
  }
  if (run.conclusion !== 'success') {
    return core.setFailed(`Isolated tests: ${run.conclusion}`);
  }

  // A workflow with only skipped jobs can also report success.
  const { data } = await actions.listJobsForWorkflowRun(request);
  const passed = data.jobs.some(
    job => job.name === 'test-reviewed-fork' && job.conclusion === 'success'
  );
  if (!passed) core.setFailed('The isolated test job did not pass.');
};
