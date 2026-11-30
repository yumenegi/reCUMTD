const {test} = require('node:test');
const assert = require('node:assert/strict');
const {tripState} = require('../src/sim/templates/playback.js');

const arr = [0, 20, 50, 60];
const dep = [0, 30, 55, 60];
const holds = [0, 6, 0, 0];

test('a bus stays at a stop through boarding and holding', () => {
  assert.deepEqual(tripState(arr, dep, holds, 10), {position: 0.5, holding: false});
  assert.deepEqual(tripState(arr, dep, holds, 21), {position: 1, holding: false});
  assert.deepEqual(tripState(arr, dep, holds, 26), {position: 1, holding: true});
  assert.deepEqual(tripState(arr, dep, holds, 30), {position: 1, holding: true});
  assert.equal(tripState(arr, dep, holds, 40).position, 1.5);
});

test('motion is continuous and monotonic across stop boundaries', () => {
  let previous = 0;
  for (let t = 0; t <= 60; t += 0.01) {
    const {position} = tripState(arr, dep, holds, t);
    assert.ok(position >= previous);
    assert.ok(position - previous < 0.003);
    previous = position;
  }
});

test('a trip is absent outside its own time range', () => {
  assert.equal(tripState(arr, dep, holds, -1), null);
  assert.equal(tripState(arr, dep, holds, 61), null);
});

test('very short links do not cause a discontinuity or overshoot', () => {
  const state = tripState([0, 0.01, 2], [0, 0.01, 2], [0, 0, 0], 0.005);
  assert.equal(state.position, 0.5);
});
