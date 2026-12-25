// The chat that the context-reuse benchmarks (reuse_ttft.mjs, reuse_browser.mjs) use.
export const TURNS = [
  ['I am planning a small vegetable garden. What should I grow first?',
    'Start with plants that forgive mistakes. Lettuce, radishes, bush beans and courgettes all grow quickly and need little care. Radishes are ready in about four weeks, so you will see a result early. Give each plant enough room, water in the morning, and keep notes about what worked.'],
  ['My garden gets sun only in the afternoon. Does that change anything?',
    'A little. Afternoon sun is hot, so leafy plants such as lettuce and spinach may wilt or go to seed in summer. Plant them where something taller gives shade. Beans, courgettes and tomatoes like the warmth, as long as they get about six hours of light. Water deeply, because the soil dries faster on that side.'],
  ['How do I prepare the soil before planting?',
    'Remove weeds with their roots, then loosen the top twenty centimetres with a fork. Mix in a layer of compost about five centimetres deep. If water stands on the surface after rain, add more compost or build a raised bed. Let the bed settle for a week, rake it level, and plant when the soil is moist but not sticky.'],
  ['What do I do about slugs?',
    'Check under pots and boards in the evening and remove them by hand. Water in the morning so the surface is dry at night. Copper tape works on pots, and a shallow dish of beer traps some of them. Protect seedlings with a cut plastic bottle until they are strong enough to survive a few bites.'],
];
const SUBJECTS = ['Tomatoes', 'Basil', 'Carrots', 'Onions', 'Peppers', 'Spinach', 'Pumpkins', 'Garlic',
  'Cabbage', 'Potatoes', 'Strawberries', 'Mint', 'Beetroot', 'Peas', 'Cucumbers', 'Leeks'];
export const question = i => `${SUBJECTS[i % SUBJECTS.length]}: when should I plant them, and how far apart?`;
